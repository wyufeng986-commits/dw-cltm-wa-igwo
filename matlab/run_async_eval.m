function run_async_eval()
    % Re-evaluate protocol-v2 E1 seed sets under asynchronous DW-CLTM.
    % Writes ONLY to experiment_results_v2/async_eval/.
    % Call after run_paper_experiments has finished the main suite.
    setup_path();
    root = fileparts(mfilename('fullpath'));
    dsDir = fullfile(root, 'dataset');
    spec0 = experiment_config('main', '');
    er = fullfile(root, spec0.results_root);
    mainDir = fullfile(er, 'main');
    outRoot = fullfile(er, 'async_eval');
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    if ~exist(outRoot, 'dir'), mkdir(outRoot); end
    ownDiary = strcmp(get(0, 'Diary'), 'off');
    if ownDiary
        diary(fullfile(logDir, ['async_eval_' datestr(now, 'yyyymmdd_HHMMSS') '.log']));
        diary on;
    end
    fprintf('=== async_eval start %s ===\n', datestr(now, 31));
    write_local_status(outRoot, 'running', 'async re-eval of E1 seeds');

    names = {'FAO_Top4', 'Synthetic_DW', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    algos = {'WA-IGWO', 'GWO', 'PSO', 'GA', 'Strength', 'PageRank', 'Degree', 'Random'};
    missing = 0;
    for d = 1:numel(names)
        for a = 1:numel(algos)
            for run_id = 0:spec0.n_runs-1
                src = fullfile(mainDir, names{d}, algos{a}, sprintf('run_%d.mat', run_id));
                if ~isfile(src)
                    missing = missing + 1;
                end
            end
        end
    end
    fprintf('main seeds missing: %d / %d\n', missing, numel(names) * numel(algos) * spec0.n_runs);
    if missing > 0
        warning('async_eval reuses main seeds; %d source files are absent and will be skipped.', missing);
    end

    try
        for d = 1:numel(names)
            matFile = fullfile(dsDir, [names{d} '.mat']);
            if ~isfile(matFile)
                warning('Missing dataset %s', matFile);
                continue;
            end
            pack = load(matFile);
            spec = experiment_config('main', names{d});
            N = pack.n_nodes;
            kN = max(1, ceil(spec.neg_frac * N));
            scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
            [~, ord] = sort(scores.out_strength, 'descend');
            S_neg = sort(ord(1:kN));
            for a = 1:numel(algos)
                for run_id = 0:spec.n_runs-1
                    src = fullfile(mainDir, names{d}, algos{a}, sprintf('run_%d.mat', run_id));
                    outd = fullfile(outRoot, names{d}, algos{a});
                    if ~exist(outd, 'dir'), mkdir(outd); end
                    outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                    if isfile(outf)
                        fprintf('skip existing %s\n', outf);
                        continue;
                    end
                    if ~isfile(src)
                        warning('Missing E1 record %s', src);
                        continue;
                    end
                    orig = load(src);
                    seeds = double(orig.seeds(:))';
                    fprintf('[async] %s %s run %d/%d  nMC=%d\n', ...
                        names{d}, algos{a}, run_id+1, spec.n_runs, spec.n_mc_final);
                    write_local_status(outRoot, 'running', ...
                        sprintf('%s %s %d/%d', names{d}, algos{a}, run_id+1, spec.n_runs));
                    rng(spec.base_seed + 1000 + run_id);
                    [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, seeds, S_neg, ...
                        spec.n_mc_final, spec.useParallel, true);
                    rec = struct('suite', 'async_eval', 'dataset', names{d}, 'algo', algos{a}, ...
                        'run', run_id, 'k_p', orig.k_p, 'k_n', orig.k_n, ...
                        'n_mc_final', spec.n_mc_final, 'seeds', seeds, ...
                        'sigma_pos_sync', orig.sigma_pos, 'sigma_neg_sync', orig.sigma_neg, ...
                        'sigma_pos_async', sp, 'sigma_neg_async', sn);
                    save(outf, '-struct', 'rec');
                end
            end
        end
        write_local_status(outRoot, 'done', 'async re-eval finished');
        fprintf('=== async_eval finished %s ===\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED async_eval: %s\n', getReport(ME, 'extended'));
        write_local_status(outRoot, 'error', ME.message);
    end
    if ownDiary
        diary off;
    end
end

function write_local_status(outRoot, state, msg)
    fid = fopen(fullfile(outRoot, 'STATUS.txt'), 'w');
    if fid < 0, return; end
    fprintf(fid, 'state=%s\n', state);
    fprintf(fid, 'time=%s\n', datestr(now, 31));
    fprintf(fid, 'msg=%s\n', msg);
    fclose(fid);
end
