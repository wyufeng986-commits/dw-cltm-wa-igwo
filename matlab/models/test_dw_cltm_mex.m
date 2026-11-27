function test_dw_cltm_mex
    thisDir = fileparts(mfilename('fullpath'));
    addpath(thisDir);
    addpath(fullfile(fileparts(thisDir), 'utils'));
    try
        compile_cltm_mex();
    catch ME
        warning('test_dw_cltm_mex:CompileFailed', '%s', ME.message);
    end

    rng(20260906);
    N = 80; L = 3;
    A_list = cell(1, L);
    for l = 1:L
        A = sprand(N, N, 0.05);
        [i, j] = find(A);
        A = sparse(i, j, lognrnd(0, 0.8, numel(i), 1), N, N);
        A = column_normalize(A - diag(diag(A)));
        A_list{l} = A;
    end
    w = layer_weights_from_strength(A_list);
    k = max(2, round(0.05 * N));
    S_pos = 1:k;
    S_neg = (k + 1):(2 * k);
    MC = 200;
    opts = struct('useAsync', false, 'layerWeights', w);

    backends = {'legacy', 'csr'};
    if exist('cltm_mc_mex', 'file') == 3
        backends{end+1} = 'mex'; %#ok<AGROW>
    end
    results = struct();
    for i = 1:numel(backends)
        setenv('DWIM_CLTM_BACKEND', backends{i});
        clear DW_CLTM_propagation
        tic;
        [p, n] = DW_CLTM_propagation(A_list, S_pos, S_neg, MC, false, opts);
        t = toc;
        results.(backends{i}) = struct('pos', p, 'neg', n, 'time', t);
        fprintf('  %-7s  pos=%.3f  neg=%.3f  %.3fs\n', backends{i}, p, n, t);
    end
    if isfield(results, 'mex')
        setenv('DWIM_CLTM_BACKEND', 'mex');
        clear DW_CLTM_propagation
        tic;
        [pp, ~] = DW_CLTM_propagation(A_list, S_pos, S_neg, MC, true, opts);
        tp = toc;
        fprintf('  mex+OpenMP  pos=%.3f  %.3fs  (serial mex %.3fs)\n', pp, tp, results.mex.time);
    end
    setenv('DWIM_CLTM_BACKEND', '');
    clear DW_CLTM_propagation
    fprintf('test_dw_cltm_mex done.\n');
end
