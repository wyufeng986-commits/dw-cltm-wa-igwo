function run_weight_v3()
% Finish the weight ablation under protocol v3.
% WA-IGWO rows already in experiment_results_v3/weight_ablation/ are skipped.
% This run adds Strength and Degree: train on the weighted graph and on the
% binarized graph, then score each seed set in both worlds.
%
%   matlab -batch "run_weight_v3"
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('weight_ablation', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    stamp = datestr(now, 'yyyymmdd_HHMMSS');
    diary(fullfile(logDir, ['weight_' stamp '.log']));
    diary on;
    fprintf('=== weight ablation protocol %s  %s ===\n', spec.protocol, datestr(now, 31));
    fprintf('pop=%d iter=%d searchMC=%d finalMC=%d runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('methods=WA-IGWO (skip if present), Strength, Degree\n');
    fprintf('results: %s\n', fullfile(er, 'weight_ablation'));
    write_status(er, 'running', 'weight ablation start');
    try
        run_main('weight_ablation', 'all');
        write_weight_summary(fullfile(er, 'weight_ablation'));
        write_status(er, 'done', 'weight ablation finished');
        fprintf('=== weight ablation finished %s ===\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED weight: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['weight: ' ME.message]);
    end
    diary off;
end

function write_weight_summary(ablDir)
    nets = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    algos = {'WA-IGWO', 'Strength', 'Degree'};
    worlds = {'weighted', 'binary'};
    fid = fopen(fullfile(fileparts(ablDir), 'summary_weight_v3.txt'), 'w');
    if fid < 0
        return;
    end
    fprintf(fid, 'Weight ablation protocol v3\n');
    fprintf(fid, 'Train on weighted or binary, score on both worlds.\n');
    fprintf(fid, 'pop=50 iter=150 searchMC=1000 finalMC=10000 runs=30\n\n');
    for d = 1:numel(nets)
        fprintf(fid, '%s\n', nets{d});
        for a = 1:numel(algos)
            ww = nan; wb = nan;
            for t = 1:numel(worlds)
                c = dir(fullfile(ablDir, nets{d}, sprintf('%s_%s_*.mat', worlds{t}, algos{a})));
                ew = nan(numel(c), 1);
                eb = nan(numel(c), 1);
                for i = 1:numel(c)
                    r = load(fullfile(c(i).folder, c(i).name));
                    ew(i) = r.eval_weighted;
                    eb(i) = r.eval_binary;
                end
                fprintf(fid, '  %-10s train=%-8s  n=%2d  evalW %7.3f ± %-6.3f  evalB %7.3f ± %-6.3f\n', ...
                    algos{a}, worlds{t}, numel(c), mean(ew), std(ew), mean(eb), std(eb));
                if strcmp(worlds{t}, 'weighted')
                    ww = mean(ew);
                else
                    wb = mean(ew);
                end
            end
            if isfinite(ww) && ww ~= 0 && isfinite(wb)
                fprintf(fid, '    drop of binary-trained seeds on the weighted world: %.2f%%\n', ...
                    100 * (ww - wb) / ww);
            end
        end
        fprintf(fid, '\n');
    end
    fclose(fid);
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
