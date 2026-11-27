function report_progress()
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('main', '');
    er = fullfile(root, spec.results_root);
    fprintf('protocol %s  pop=%d iter=%d searchMC=%d finalMC=%d runs=%d\n', ...
        spec.protocol, spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('=== DWIM progress %s ===\n', datestr(now, 31));
    if isfile(fullfile(er, 'STATUS.txt'))
        fprintf('%s', fileread(fullfile(er, 'STATUS.txt')));
    end
    if isfile(fullfile(er, 'HEARTBEAT.txt'))
        fprintf('heartbeat: %s', fileread(fullfile(er, 'HEARTBEAT.txt')));
    end
    suites = {'main', 'budget', 'weight_ablation', 'greedy', ...
        'algorithm_ablation', 'layer_weight', 'antagonist', 'async_eval'};
    for i = 1:numel(suites)
        d = fullfile(er, suites{i});
        if ~isfolder(d)
            fprintf('%-20s  (not started)\n', suites{i});
            continue;
        end
        mats = dir(fullfile(d, '**', 'run_*.mat'));
        extra = dir(fullfile(d, '**', '*_*.mat'));
        fprintf('%-20s  run_files=%d  other_mat=%d\n', suites{i}, numel(mats), numel(extra));
    end
    ds = dir(fullfile(root, 'dataset', '*.mat'));
    fprintf('datasets: %s\n', strjoin({ds.name}, ', '));
end
