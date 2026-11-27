function run_baselines_v3()
% Re-run main-table baselines under protocol v3 so they share the same
% budget as the elite_cross WA-IGWO already stored in experiment_results_v3.
% Does not touch experiment_results/ or re-run WA-IGWO.
%
%   matlab -batch "run_baselines_v3"
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('main', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    stamp = datestr(now, 'yyyymmdd_HHMMSS');
    diary(fullfile(logDir, ['baselines_' stamp '.log']));
    diary on;

    nets = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    % Heuristics first (cheap), then swarm controls. WA-IGWO is skipped.
    algos = {'Strength', 'PageRank', 'Degree', 'Random', 'GWO', 'PSO', 'GA'};

    fprintf('=== baselines protocol %s  %s ===\n', spec.protocol, datestr(now, 31));
    fprintf('pop=%d iter=%d searchMC=%d finalMC=%d runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('algos: %s\n', strjoin(algos, ', '));
    fprintf('results: %s\n', er);
    write_status(er, 'running', 'baselines start');

    for d = 1:numel(nets)
        packFile = fullfile(root, 'dataset', [nets{d} '.mat']);
        if ~isfile(packFile)
            warning('Missing %s', packFile);
            continue;
        end
        pack = load(packFile);
        N = pack.n_nodes;
        kP = max(1, ceil(spec.seed_frac * N));
        kN = max(1, ceil(spec.neg_frac * N));
        scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
        [~, ord] = sort(scores.out_strength, 'descend');
        S_neg = sort(ord(1:kN));

        for a = 1:numel(algos)
            tag = sprintf('main/%s/%s', nets{d}, algos{a});
            fprintf('\n======== %s  %s ========\n', tag, datestr(now, 31));
            write_status(er, 'running', tag);
            outd = fullfile(er, 'main', nets{d}, algos{a});
            if ~exist(outd, 'dir'), mkdir(outd); end
            for run_id = 0:spec.n_runs-1
                outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                if isfile(outf)
                    fprintf('skip existing %s\n', outf);
                    continue;
                end
                fprintf('[main] %s %s run %d/%d  kP=%d\n', ...
                    nets{d}, algos{a}, run_id+1, spec.n_runs, kP);
                opts = spec;
                opts.rng_seed = spec.base_seed + run_id;
                try
                    res = run_named_algo(algos{a}, pack, kP, S_neg, opts);
                    [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, ...
                        spec.n_mc_final, spec.useParallel, false);
                    rec = struct('suite', 'main', 'dataset', nets{d}, 'algo', algos{a}, ...
                        'run', run_id, 'k_p', kP, 'k_n', kN, 'seed_frac', spec.seed_frac, ...
                        'protocol', spec.protocol, 'pop_size', spec.pop_size, ...
                        'max_iter', spec.max_iter, 'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, ...
                        'search_fitness', res.fitness, 'n_eval', res.n_eval, ...
                        'sigma_pos', sp, 'sigma_neg', sn, 'seeds', res.seeds, 'curve', res.curve);
                    save(outf, '-struct', 'rec');
                    fprintf('  sigma+ = %.3f\n', sp);
                catch ME
                    fprintf(2, 'FAILED %s run %d: %s\n', tag, run_id, getReport(ME, 'extended'));
                    write_status(er, 'error', sprintf('%s run %d: %s', tag, run_id, ME.message));
                end
            end
        end
    end

    summarize_main_v3(er, nets, [{'WA-IGWO'}, algos]);
    write_status(er, 'done', 'baselines finished');
    fprintf('=== baselines finished %s ===\n', datestr(now, 31));
    diary off;
end

function summarize_main_v3(er, nets, algos)
    outTxt = fullfile(er, 'summary_main_v3.txt');
    fid = fopen(outTxt, 'w');
    if fid < 0
        return;
    end
    fprintf(fid, 'Main comparison under protocol v3 (mean ± std of sigma+, 30 runs)\n');
    fprintf(fid, 'pop=50 iter=150 searchMC=1000 finalMC=10000  k=0.05N\n\n');
    fprintf(fid, '%-12s', 'Method');
    for d = 1:numel(nets)
        fprintf(fid, '  %-22s', nets{d});
    end
    fprintf(fid, '\n');

    means = nan(numel(algos), numel(nets));
    stds = nan(numel(algos), numel(nets));
    for a = 1:numel(algos)
        fprintf(fid, '%-12s', algos{a});
        for d = 1:numel(nets)
            c = dir(fullfile(er, 'main', nets{d}, algos{a}, 'run_*.mat'));
            if isempty(c)
                fprintf(fid, '  %-22s', 'MISSING');
                continue;
            end
            sp = zeros(numel(c), 1);
            for i = 1:numel(c)
                r = load(fullfile(c(i).folder, c(i).name));
                sp(i) = r.sigma_pos;
            end
            means(a, d) = mean(sp);
            stds(a, d) = std(sp);
            fprintf(fid, '  %6.3f ± %-12.3f', means(a, d), stds(a, d));
        end
        fprintf(fid, '\n');
    end
    fprintf(fid, '\nBest method per network:\n');
    for d = 1:numel(nets)
        [mx, ib] = max(means(:, d));
        if isnan(mx)
            fprintf(fid, '  %s: incomplete\n', nets{d});
        else
            fprintf(fid, '  %s: %s  %.4f\n', nets{d}, algos{ib}, mx);
        end
    end
    fclose(fid);
    fprintf('Wrote %s\n', outTxt);
end

function write_status(er, state, msg)
    if ~exist(er, 'dir'), mkdir(er); end
    fid = fopen(fullfile(er, 'STATUS.txt'), 'w');
    if fid < 0
        return;
    end
    fprintf(fid, 'state=%s\n', state);
    fprintf(fid, 'time=%s\n', datestr(now, 31));
    fprintf(fid, 'msg=%s\n', msg);
    fclose(fid);
end
