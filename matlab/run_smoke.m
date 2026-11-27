function run_smoke()
    setup_path();
    thisDir = fileparts(mfilename('fullpath'));
    matFile = fullfile(thisDir, 'dataset', 'Synthetic_DW.mat');
    if ~isfile(matFile)
        fprintf('Building datasets first...\n');
        build_experiment_datasets();
    end
    pack = load(matFile);
    spec = experiment_config('smoke', pack.name);
    spec.useParallel = true;
    N = pack.n_nodes;
    kP = max(1, ceil(spec.seed_frac * N));
    kN = max(1, ceil(spec.neg_frac * N));
    scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
    [~, ord] = sort(scores.out_strength, 'descend');
    S_neg = sort(ord(1:kN));
    fprintf('Smoke | %s N=%d L=%d kP=%d kN=%d\n', pack.name, N, pack.n_layers, kP, kN);

    algos = {'WA-IGWO', 'GWO', 'Strength'};
    outRoot = fullfile(thisDir, spec.results_root, 'smoke');
    if ~exist(outRoot, 'dir'), mkdir(outRoot); end
    summary = [];
    for a = 1:numel(algos)
        for run_id = 0:spec.n_runs-1
            fprintf('  %s run %d/%d\n', algos{a}, run_id + 1, spec.n_runs);
            opts = spec;
            opts.rng_seed = spec.base_seed + run_id;
            res = run_named_algo(algos{a}, pack, kP, S_neg, opts);
            [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, ...
                spec.n_mc_final, spec.useParallel, false);
            rec = struct('algo', algos{a}, 'run', run_id, 'search_fitness', res.fitness, ...
                'n_eval', res.n_eval, 'sigma_pos', sp, 'sigma_neg', sn, 'seeds', res.seeds);
            d = fullfile(outRoot, algos{a});
            if ~exist(d, 'dir'), mkdir(d); end
            save(fullfile(d, sprintf('run_%d.mat', run_id)), '-struct', 'rec');
            summary = [summary; rec]; %#ok<AGROW>
            fprintf('    sigma+=%.2f  search=%.2f\n', sp, res.fitness);
        end
    end
    save(fullfile(outRoot, 'summary.mat'), 'summary');
    fprintf('Smoke finished. Results in %s\n', outRoot);
end
