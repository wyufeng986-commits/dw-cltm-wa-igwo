function run_greedy()
    % CELF lazy greedy under DW-CLTM, aligned with protocol v2.
    % Writes ONLY to experiment_results_v2/greedy/.
    setup_path();
    root = fileparts(mfilename('fullpath'));
    dsDir = fullfile(root, 'dataset');
    spec0 = experiment_config('greedy', '');
    er = fullfile(root, spec0.results_root);
    outRoot = fullfile(er, 'greedy');
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    if ~exist(outRoot, 'dir'), mkdir(outRoot); end
    diaryWasOn = strcmp(get(0, 'Diary'), 'on');
    if ~diaryWasOn
        diary(fullfile(logDir, ['greedy_' datestr(now, 'yyyymmdd_HHMMSS') '.log']));
        diary on;
    end
    fprintf('=== greedy/CELF start %s ===\n', datestr(now, 31));
    write_local_status(outRoot, 'running', 'CELF under DW-CLTM');

    names = {'FAO_Top4', 'Synthetic_DW', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    try
        for d = 1:numel(names)
            matFile = fullfile(dsDir, [names{d} '.mat']);
            if ~isfile(matFile)
                warning('Missing dataset %s', matFile);
                continue;
            end
            pack = load(matFile);
            spec = experiment_config('greedy', names{d});
            N = pack.n_nodes;
            kP = max(1, ceil(spec.seed_frac * N));
            kN = max(1, ceil(spec.neg_frac * N));
            scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
            [~, ord] = sort(scores.out_strength, 'descend');
            S_neg = sort(ord(1:kN));
            for run_id = 0:spec.n_runs-1
                outd = fullfile(outRoot, names{d}, 'CELF');
                if ~exist(outd, 'dir'), mkdir(outd); end
                outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                if isfile(outf)
                    fprintf('skip existing %s\n', outf);
                    continue;
                end
                fprintf('[CELF] %s run %d/%d  kP=%d kN=%d nMC=%d\n', ...
                    names{d}, run_id+1, spec.n_runs, kP, kN, spec.n_mc);
                write_local_status(outRoot, 'running', ...
                    sprintf('%s CELF %d/%d', names{d}, run_id+1, spec.n_runs));
                opts = spec;
                opts.rng_seed = spec.base_seed + run_id;
                t0 = tic;
                res = CELF_Greedy(pack.layers, pack.layer_weights, kP, S_neg, opts);
                search_sec = toc(t0);
                t1 = tic;
                [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, ...
                    spec.n_mc_final, spec.useParallel, false);
                final_sec = toc(t1);
                rec = struct('suite', 'greedy', 'dataset', names{d}, 'algo', 'CELF', ...
                    'run', run_id, 'k_p', kP, 'k_n', kN, ...
                    'search_fitness', res.fitness, 'n_eval', res.n_eval, ...
                    'elapsed_search_sec', search_sec, 'elapsed_final_sec', final_sec, ...
                    'sigma_pos', sp, 'sigma_neg', sn, 'seeds', res.seeds, 'curve', res.curve);
                save(outf, '-struct', 'rec');
                fprintf('  saved sigma+=%.3f  n_eval=%d  search=%.1fs\n', sp, res.n_eval, search_sec);
            end
        end
        write_local_status(outRoot, 'done', 'CELF finished');
        fprintf('=== greedy/CELF finished %s ===\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED greedy: %s\n', getReport(ME, 'extended'));
        write_local_status(outRoot, 'error', ME.message);
    end
    if ~diaryWasOn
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
