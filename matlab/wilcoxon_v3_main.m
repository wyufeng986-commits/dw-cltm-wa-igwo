function wilcoxon_v3_main()
    er = fullfile(fileparts(mfilename('fullpath')), 'experiment_results_v3', 'main');
    nets = {'Synthetic_DW', 'FAO_Top4', 'Bitcoin_OTC_T3', 'Email_EU_T3'};
    bases = {'GWO', 'PSO', 'GA', 'Strength', 'PageRank', 'Degree', 'Random'};
    for d = 1:numel(nets)
        wa = load_sp(er, nets{d}, 'WA-IGWO');
        fprintf('%s n=%d mean=%.4f\n', nets{d}, numel(wa), mean(wa));
        for b = 1:numel(bases)
            x = load_sp(er, nets{d}, bases{b});
            p = ranksum(wa, x, 'tail', 'right');
            fprintf('  vs %-10s n=%d  p=%.3e  delta=%+.4f\n', bases{b}, numel(x), p, mean(wa) - mean(x));
        end
    end
end

function sp = load_sp(er, net, algo)
    c = dir(fullfile(er, net, algo, 'run_*.mat'));
    sp = zeros(numel(c), 1);
    for i = 1:numel(c)
        r = load(fullfile(c(i).folder, c(i).name));
        sp(i) = r.sigma_pos;
    end
end
