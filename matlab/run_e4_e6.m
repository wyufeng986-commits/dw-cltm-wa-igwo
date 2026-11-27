function run_e4_e6()
    % E4 layer-weight mixing and E6 antagonist size.
    % Writes ONLY to experiment_results_v2/layer_weight and .../antagonist.
    % Not part of run_paper_experiments. Prefer run_followup_experiments.
    %
    % E4 networks are FAO_Top4 and Synthetic_DW, where layers are different
    % relations rather than time slices. Schemes: strength (paper, w proportional
    % to sqrt of layer strength), uniform, and edges (w proportional to sqrt of
    % edge count). The antagonist stays the main-table opponent.
    % E6 keeps k_P/N = 0.05 and sets k_N/N in {0.03, 0.05, 0.08} on all four
    % networks. Opponent ranking is the same layer-weighted out-strength as main.
    setup_path();
    root = fileparts(mfilename('fullpath'));
    dsDir = fullfile(root, 'dataset');
    spec0 = experiment_config('layer_weight', '');
    er = fullfile(root, spec0.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    ownDiary = strcmp(get(0, 'Diary'), 'off');
    if ownDiary
        diary(fullfile(logDir, ['e4_e6_' datestr(now, 'yyyymmdd_HHMMSS') '.log']));
        diary on;
    end
    fprintf('=== E4/E6 start %s ===\n', datestr(now, 31));
    write_status(er, 'running', 'E4 layer_weight');

    try
        run_layer_weight(dsDir, er);
        fprintf('======== JOB DONE E4  %s ========\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED E4: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['E4: ' ME.message]);
    end

    write_status(er, 'running', 'E6 antagonist');
    try
        run_antagonist(dsDir, er);
        fprintf('======== JOB DONE E6  %s ========\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED E6: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['E6: ' ME.message]);
    end

    write_status(er, 'done', 'E4/E6 finished');
    fprintf('=== E4/E6 finished %s ===\n', datestr(now, 31));
    if ownDiary
        diary off;
    end
end

function run_layer_weight(dsDir, er)
    names = {'FAO_Top4', 'Synthetic_DW'};
    schemes = {'strength', 'uniform', 'edges'};
    algos = {'WA-IGWO', 'Strength'};
    for d = 1:numel(names)
        pack0 = load(fullfile(dsDir, [names{d} '.mat']));
        spec = experiment_config('layer_weight', names{d});
        N = pack0.n_nodes;
        kP = max(1, ceil(spec.seed_frac * N));
        kN = max(1, ceil(spec.neg_frac * N));
        % Freeze the antagonist at the main-table rule (layer-weighted out-strength
        % under sqrt-strength weights). Only the diffusion and protagonist ranking
        % change with the mixing scheme, so a drop is not an opponent swap.
        S_neg = antagonist_from_strength(pack0.layers, pack0.layer_weights, kN);
        for s = 1:numel(schemes)
            w = mixing_weights(pack0.layers, schemes{s}, pack0.layer_weights);
            pack = pack0;
            pack.layer_weights = w;
            for a = 1:numel(algos)
                for run_id = 0:spec.n_runs-1
                    outd = fullfile(er, 'layer_weight', ...
                        names{d}, schemes{s}, algos{a});
                    if ~exist(outd, 'dir'), mkdir(outd); end
                    outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                    if isfile(outf)
                        fprintf('skip existing %s\n', outf);
                        continue;
                    end
                    fprintf('[E4] %s mix=%s %s run %d/%d\n', names{d}, schemes{s}, algos{a}, run_id+1, spec.n_runs);
                    touch_hb(er, sprintf('E4 %s %s %s %d/%d', names{d}, schemes{s}, algos{a}, run_id+1, spec.n_runs));
                    opts = spec;
                    opts.rng_seed = spec.base_seed + run_id;
                    res = run_named_algo(algos{a}, pack, kP, S_neg, opts);
                    [sp, sn] = eval_sigma(pack.layers, w, res.seeds, S_neg, spec.n_mc_final, true, false);
                    rec = struct('suite', 'layer_weight', 'protocol', spec.protocol, ...
                        'dataset', names{d}, 'mixing', schemes{s}, 'algo', algos{a}, ...
                        'run', run_id, 'k_p', kP, 'k_n', kN, ...
                        'seed_frac', spec.seed_frac, 'neg_frac', spec.neg_frac, ...
                        'pop_size', spec.pop_size, 'max_iter', spec.max_iter, ...
                        'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, ...
                        'layer_weights', w, 'n_eval', res.n_eval, ...
                        'search_fitness', res.fitness, 'sigma_pos', sp, 'sigma_neg', sn, ...
                        'seeds', res.seeds, 'curve', res.curve);
                    save(outf, '-struct', 'rec');
                end
            end
        end
    end
end

function run_antagonist(dsDir, er)
    names = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    kn_fracs = [0.03, 0.05, 0.08];
    algos = {'WA-IGWO', 'Strength', 'Degree'};
    for d = 1:numel(names)
        matFile = fullfile(dsDir, [names{d} '.mat']);
        if ~isfile(matFile)
            warning('Missing %s', matFile);
            continue;
        end
        pack = load(matFile);
        spec = experiment_config('antagonist', names{d});
        N = pack.n_nodes;
        kP = max(1, ceil(spec.seed_frac * N));
        scores = ComputeWeightedScores(pack.layers, pack.layer_weights);
        [~, ord] = sort(scores.out_strength, 'descend');
        for fi = 1:numel(kn_fracs)
            kN = max(1, ceil(kn_fracs(fi) * N));
            S_neg = sort(ord(1:kN));
            for a = 1:numel(algos)
                for run_id = 0:spec.n_runs-1
                    outd = fullfile(er, 'antagonist', names{d}, ...
                        sprintf('kn_%.2f', kn_fracs(fi)), algos{a});
                    if ~exist(outd, 'dir'), mkdir(outd); end
                    outf = fullfile(outd, sprintf('run_%d.mat', run_id));
                    if isfile(outf)
                        fprintf('skip existing %s\n', outf);
                        continue;
                    end
                    fprintf('[E6] %s kN/N=%.2f %s run %d/%d  kP=%d kN=%d\n', ...
                        names{d}, kn_fracs(fi), algos{a}, run_id+1, spec.n_runs, kP, kN);
                    touch_hb(er, sprintf('E6 %s kn_%.2f %s %d/%d', names{d}, kn_fracs(fi), algos{a}, run_id+1, spec.n_runs));
                    opts = spec;
                    opts.rng_seed = spec.base_seed + run_id;
                    res = run_named_algo(algos{a}, pack, kP, S_neg, opts);
                    [sp, sn] = eval_sigma(pack.layers, pack.layer_weights, res.seeds, S_neg, ...
                        spec.n_mc_final, true, false);
                    rec = struct('suite', 'antagonist', 'protocol', spec.protocol, ...
                        'dataset', names{d}, 'algo', algos{a}, 'run', run_id, ...
                        'k_p', kP, 'k_n', kN, 'seed_frac', spec.seed_frac, 'neg_frac', kn_fracs(fi), ...
                        'pop_size', spec.pop_size, 'max_iter', spec.max_iter, ...
                        'n_mc', spec.n_mc, 'n_mc_final', spec.n_mc_final, 'n_eval', res.n_eval, ...
                        'search_fitness', res.fitness, 'sigma_pos', sp, 'sigma_neg', sn, ...
                        'seeds', res.seeds, 'curve', res.curve);
                    save(outf, '-struct', 'rec');
                end
            end
        end
    end
end

function S_neg = antagonist_from_strength(layers, w, kN)
    scores = ComputeWeightedScores(layers, w);
    [~, ord] = sort(scores.out_strength, 'descend');
    S_neg = sort(ord(1:kN));
end

function w = mixing_weights(layers, scheme, default_w)
    switch scheme
        case 'strength'
            w = default_w(:)';
        case 'uniform'
            L = numel(layers);
            w = ones(1, L) / L;
        case 'edges'
            w = layer_weights_from_edges(layers);
        otherwise
            error('unknown mixing %s', scheme);
    end
    w = w / sum(w);
end

function write_status(er, state, msg)
    if ~exist(er, 'dir'), mkdir(er); end
    fid = fopen(fullfile(er, 'STATUS.txt'), 'w');
    if fid < 0, return; end
    fprintf(fid, 'state=%s\n', state);
    fprintf(fid, 'time=%s\n', datestr(now, 31));
    fprintf(fid, 'msg=%s\n', msg);
    fclose(fid);
end

function touch_hb(er, msg)
    if ~exist(er, 'dir'), mkdir(er); end
    fid = fopen(fullfile(er, 'HEARTBEAT.txt'), 'w');
    if fid < 0, return; end
    fprintf(fid, '%s | %s\n', datestr(now, 31), msg);
    fclose(fid);
end
