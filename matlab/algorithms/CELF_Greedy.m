function result = CELF_Greedy(A_list, w, k, S_neg, opts)
    % Lazy greedy (CELF) for max sigma^+(S_P | S_N) under DW-CLTM.
    % Competitive LT is not submodular; CELF is used as the standard
    % lazy-greedy baseline, not as a guarantee.
    if ~isfield(opts, 'n_mc'), opts.n_mc = 1000; end
    if ~isfield(opts, 'useParallel'), opts.useParallel = true; end
    if isfield(opts, 'rng_seed') && ~isempty(opts.rng_seed)
        rng(opts.rng_seed);
    end

    N = size(A_list{1}, 1);
    forbid = false(1, N);
    S_neg = S_neg(:)';
    forbid(S_neg) = true;
    cand = find(~forbid);
    k = min(k, numel(cand));
    n_mc = opts.n_mc;
    usePar = opts.useParallel;

    gain = -inf(1, N);
    last = -ones(1, N);
    n_eval = 0;
    sigma_S = 0;
    S = [];
    curve = zeros(1, k);

    t0 = tic;
    for ii = 1:numel(cand)
        u = cand(ii);
        gain(u) = eval_sigma(A_list, w, u, S_neg, n_mc, usePar, false);
        last(u) = 0;
        n_eval = n_eval + 1;
    end

    picked = false(1, N);
    picked(S_neg) = true;
    for t = 1:k
        while true
            gain(picked) = -inf;
            [best_g, u] = max(gain);
            if ~(best_g > -inf)
                break;
            end
            if last(u) == t - 1
                S(end+1) = u; %#ok<AGROW>
                picked(u) = true;
                gain(u) = -inf;
                sigma_S = eval_sigma(A_list, w, S, S_neg, n_mc, usePar, false);
                n_eval = n_eval + 1;
                curve(t) = sigma_S;
                break;
            end
            gain(u) = eval_sigma(A_list, w, [S, u], S_neg, n_mc, usePar, false) - sigma_S;
            last(u) = t - 1;
            n_eval = n_eval + 1;
        end
        fprintf('  CELF step %d/%d  |S|=%d  n_eval=%d  sigma~%.3f\n', t, k, numel(S), n_eval, curve(t));
    end

    elapsed = toc(t0);
    seeds = sort(S);
    result = struct('seeds', seeds, 'fitness', sigma_S, 'curve', curve, ...
        'n_eval', n_eval, 'elapsed_sec', elapsed);
end
