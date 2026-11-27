function run_main(suite, dataset)
    if nargin < 1, suite = 'main'; end
    if nargin < 2, dataset = 'Synthetic_DW'; end
    setup_path();
    thisDir = fileparts(mfilename('fullpath'));
    dsDir = fullfile(thisDir, 'dataset');
    spec0 = experiment_config(suite, dataset);
    er = fullfile(thisDir, spec0.results_root);
    fprintf('Protocol %s  pop=%d iter=%d searchMC=%d finalMC=%d runs=%d  -> %s\n', ...
        spec0.protocol, spec0.pop_size, spec0.max_iter, spec0.n_mc, spec0.n_mc_final, spec0.n_runs, er);
    if strcmpi(dataset, 'all')
        names = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    else
        names = {dataset};
    end

    switch suite
        case 'weight_ablation'
            run_weight_ablation(dsDir, thisDir, er);
            return;
        case 'algorithm_ablation'
            run_algorithm_ablation(dsDir, thisDir, er, names);
            return;
        case 'budget'
            fracs = [0.02, 0.03, 0.05, 0.08, 0.10];
            algos = {'WA-IGWO', 'GWO', 'Strength', 'Degree'};
        otherwise
            fracs = 0.05;
            algos = {'WA-IGWO', 'GWO', 'PSO', 'GA', 'Strength', 'PageRank', 'Degree', 'Random'};
    end

    all_rows = {};
    for d = 1:numel(names)
        matFile = fullfile(dsDir, [names{d} '.mat']);
        if ~isfile(matFile)
            warning('Missing %s — run build_experiment_datasets', matFile);
            continue;
        end
        pack = load(matFile);
        spec = experiment_config(suite, names{d});
        for fi = 1:numel(fracs)
            spec.seed_frac = fracs(fi);
            N = pack.n_nodes;
            kP = max(1, ceil(spec.seed_frac * N));
            kN = max(1, ceil(spec.neg_frac * N));
            scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
            [~, ord] = sort(scores.out_strength, 'descend');
            S_neg = sort(ord(1:kN));
            for a = 1:numel(algos)
                for run_id = 0:spec.n_runs-1
                    if strcmp(suite, 'budget')
                        outd = fullfile(er, suite, names{d}, ...
                            sprintf('frac_%.2f', spec.seed_frac), algos{a});
                    else
                        outd = fullfile(er, suite, names{d}, algos{a});
                    end
                    if ~exist(outd, 'dir'), mkdir(outd); end
                    outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                    if isfile(outf)
                        fprintf('skip existing %s\n', outf);
                        all_rows{end+1} = load(outf); %#ok<AGROW>
                        continue;
                    end
                    fprintf('[%s] %s %s run %d/%d  kP=%d\n', suite, names{d}, algos{a}, run_id+1, spec.n_runs, kP);
                    touch_heartbeat(thisDir, sprintf('%s %s %s run %d/%d', suite, names{d}, algos{a}, run_id+1, spec.n_runs));
                    opts = spec;
                    opts.rng_seed = spec.base_seed + run_id;
                    res = run_named_algo(algos{a}, pack, kP, S_neg, opts);
                    [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, ...
                        spec.n_mc_final, spec.useParallel, false);
                    rec = struct('suite', suite, 'dataset', names{d}, 'algo', algos{a}, ...
                        'run', run_id, 'k_p', kP, 'k_n', kN, 'seed_frac', spec.seed_frac, ...
                        'protocol', spec.protocol, 'pop_size', spec.pop_size, ...
                        'max_iter', spec.max_iter, 'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, ...
                        'search_fitness', res.fitness, 'n_eval', res.n_eval, ...
                        'sigma_pos', sp, 'sigma_neg', sn, 'seeds', res.seeds, 'curve', res.curve);
                    save(outf, '-struct', 'rec');
                    all_rows{end+1} = rec; %#ok<AGROW>
                end
            end
        end
    end
    outRoot = fullfile(er, suite);
    if ~exist(outRoot, 'dir'), mkdir(outRoot); end
    save(fullfile(outRoot, 'summary.mat'), 'all_rows');
    fprintf('Done. %d records in %s\n', numel(all_rows), outRoot);
end

function run_weight_ablation(dsDir, thisDir, er)
    pairs = {
        'FAO_Top4', 'FAO_Top4_binary'
        'Synthetic_DW', 'Synthetic_DW_binary'
        'Email_EU_T3', 'Email_EU_T3_binary'
        'Bitcoin_OTC_T3', 'Bitcoin_OTC_T3_binary'
        };
    rows = {};
    for p = 1:size(pairs, 1)
        wf = fullfile(dsDir, [pairs{p, 1} '.mat']);
        bf = fullfile(dsDir, [pairs{p, 2} '.mat']);
        if ~isfile(wf) || ~isfile(bf)
            warning('skip pair %s', pairs{p, 1});
            continue;
        end
        wpack = load(wf); bpack = load(bf);
        spec = experiment_config('weight_ablation', pairs{p, 1});
        N = wpack.n_nodes;
        kP = max(1, ceil(spec.seed_frac * N));
        kN = max(1, ceil(spec.neg_frac * N));
        sw = ComputeWeightedScores(wpack.layers, wpack.layer_weights);
        sb = ComputeWeightedScores(bpack.layers, bpack.layer_weights);
        [~, ow] = sort(sw.out_strength, 'descend');
        [~, ob] = sort(sb.out_strength, 'descend');
        SNw = sort(ow(1:kN)); SNb = sort(ob(1:kN));
        worlds = {wpack, bpack; SNw, SNb; 'weighted', 'binary'};
        for wi = 1:2
            pack = worlds{1, wi}; SN = worlds{2, wi}; tag = worlds{3, wi};
            for algo = {'WA-IGWO', 'Strength', 'Degree'}
                for run_id = 0:spec.n_runs-1
                    outd = fullfile(er, 'weight_ablation', pairs{p, 1});
                    if ~exist(outd, 'dir'), mkdir(outd); end
                    outf = fullfile(outd, sprintf('%s_%s_%d.mat', tag, algo{1}, run_id));
                    if isfile(outf)
                        fprintf('skip existing %s\n', outf);
                        rows{end+1} = load(outf); %#ok<AGROW>
                        continue;
                    end
                    fprintf('[weight] %s train=%s %s run %d\n', pairs{p, 1}, tag, algo{1}, run_id+1);
                    touch_heartbeat(thisDir, sprintf('weight %s %s %s %d', pairs{p, 1}, tag, algo{1}, run_id+1));
                    opts = spec; opts.rng_seed = spec.base_seed + run_id;
                    res = run_named_algo(algo{1}, pack, kP, SN, opts);
                    [spw, ~] = eval_sigma(wpack.layers, wpack.layer_weights, res.seeds, SNw, spec.n_mc_final, true, false);
                    [spb, ~] = eval_sigma(bpack.layers, bpack.layer_weights, res.seeds, SNb, spec.n_mc_final, true, false);
                    rec = struct('dataset', pairs{p, 1}, 'train_world', tag, 'algo', algo{1}, ...
                        'run', run_id, 'protocol', spec.protocol, ...
                        'pop_size', spec.pop_size, 'max_iter', spec.max_iter, ...
                        'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, ...
                        'eval_weighted', spw, 'eval_binary', spb, 'seeds', res.seeds);
                    save(outf, '-struct', 'rec');
                    rows{end+1} = rec; %#ok<AGROW>
                end
            end
        end
    end
    if ~exist(fullfile(er, 'weight_ablation'), 'dir')
        mkdir(fullfile(er, 'weight_ablation'));
    end
    save(fullfile(er, 'weight_ablation', 'summary.mat'), 'rows');
end

function run_algorithm_ablation(dsDir, thisDir, er, names)
    variants = {'Full', {}; 'noI1', {'I1'}; 'noI2', {'I2'}; 'noI3', {'I3'}; 'noI4', {'I4'}; 'noI5', {'I5'}};
    known = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    target = intersect(known, names, 'stable');
    rows = {};
    for d = 1:numel(target)
        matFile = fullfile(dsDir, [target{d} '.mat']);
        if ~isfile(matFile)
            warning('Missing %s — run build_experiment_datasets', matFile);
            continue;
        end
        pack = load(matFile);
        spec = experiment_config('algorithm_ablation', target{d});
        N = pack.n_nodes;
        kP = max(1, ceil(spec.seed_frac * N));
        kN = max(1, ceil(spec.neg_frac * N));
        sc = ComputeWeightedScores(pack.layers, pack.layer_weights);
        [~, ord] = sort(sc.out_strength, 'descend');
        S_neg = sort(ord(1:kN));
        for v = 1:size(variants, 1)
            off = variants{v, 2};
            if isempty(off)
                disabled = 'none';
            else
                disabled = off{1};
            end
            for run_id = 0:spec.n_runs-1
                outd = fullfile(er, 'algorithm_ablation', target{d}, variants{v, 1});
                if ~exist(outd, 'dir'), mkdir(outd); end
                outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                if isfile(outf)
                    fprintf('skip existing %s\n', outf);
                    rows{end+1} = load(outf); %#ok<AGROW>
                    continue;
                end
                opts = spec; opts.rng_seed = spec.base_seed + run_id;
                opts.disable = off;
                fprintf('[ablation] %s %s run %d/%d\n', target{d}, variants{v, 1}, run_id+1, spec.n_runs);
                touch_heartbeat(thisDir, sprintf('ablation %s %s %d/%d', target{d}, variants{v, 1}, run_id+1, spec.n_runs));
                res = WA_IGWO(pack.layers, pack.layer_weights, kP, S_neg, opts);
                [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, spec.n_mc_final, true, false);
                rec = struct('suite', 'algorithm_ablation', 'protocol', spec.protocol, ...
                    'dataset', target{d}, 'variant', variants{v, 1}, 'disabled', disabled, ...
                    'algo', 'WA-IGWO', 'run', run_id, ...
                    'k_p', kP, 'k_n', kN, 'seed_frac', spec.seed_frac, 'neg_frac', spec.neg_frac, ...
                    'pop_size', spec.pop_size, 'max_iter', spec.max_iter, ...
                    'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, 'n_eval', res.n_eval, ...
                    'search_fitness', res.fitness, 'sigma_pos', sp, 'sigma_neg', sn, ...
                    'seeds', res.seeds, 'curve', res.curve);
                save(outf, '-struct', 'rec');
                rows{end+1} = rec; %#ok<AGROW>
            end
        end
    end
    if ~exist(fullfile(er, 'algorithm_ablation'), 'dir')
        mkdir(fullfile(er, 'algorithm_ablation'));
    end
    save(fullfile(er, 'algorithm_ablation', 'summary.mat'), 'rows');
end

function touch_heartbeat(thisDir, msg)
    spec = experiment_config('main', '');
    d = fullfile(thisDir, spec.results_root);
    if ~exist(d, 'dir'), mkdir(d); end
    fid = fopen(fullfile(d, 'HEARTBEAT.txt'), 'w');
    if fid < 0
        return;
    end
    fprintf(fid, '%s | %s\n', datestr(now, 31), msg);
    fclose(fid);
end
