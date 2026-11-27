function run_paper_experiments()
% Server entry for protocol v2. Does not write into experiment_results/.
% Launch from the matlab directory:
%   matlab -batch "run_paper_experiments"
%
% Included, in order: main comparison, weight cross-evaluation on all four
% networks (Email and Bitcoin are the added pairs), seed-budget scan, CELF.
% Operator ablation, layer-weight mixing, antagonist size, and asynchronous
% re-evaluation are not in this batch. After it finishes, launch
%   matlab -batch "run_followup_experiments"
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('main', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    stamp = datestr(now, 'yyyymmdd_HHMMSS');
    diary(fullfile(logDir, ['paper_' stamp '.log']));
    diary on;
    write_status(er, 'running', 'build datasets');
    fprintf('=== DWIM protocol %s start %s ===\n', spec.protocol, datestr(now, 31));
    fprintf('pop=%d  iter=%d  searchMC=%d  finalMC=%d  runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('results: %s\n', er);

    try
        build_experiment_datasets();
    catch ME
        fprintf(2, 'Dataset build failed: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['build: ' ME.message]);
    end

    jobs = {
        'main', 'Synthetic_DW'
        'main', 'FAO_Top4'
        'main', 'Bitcoin_OTC_T3'
        'main', 'Email_EU_T3'
        'weight_ablation', 'all'
        'budget', 'Synthetic_DW'
        'budget', 'FAO_Top4'
        'budget', 'Bitcoin_OTC_T3'
        'budget', 'Email_EU_T3'
        };

    for i = 1:size(jobs, 1)
        suite = jobs{i, 1};
        ds = jobs{i, 2};
        tag = sprintf('%s/%s', suite, ds);
        fprintf('\n======== JOB %d/%d  %s  %s ========\n', i, size(jobs, 1), tag, datestr(now, 31));
        write_status(er, 'running', sprintf('JOB %d/%d %s', i, size(jobs, 1), tag));
        try
            run_main(suite, ds);
            fprintf('======== JOB DONE %s  %s ========\n', tag, datestr(now, 31));
        catch ME
            fprintf(2, 'FAILED %s: %s\n', tag, getReport(ME, 'extended'));
            write_status(er, 'error', sprintf('%s: %s', tag, ME.message));
        end
    end

    fprintf('\n======== JOB CELF  %s ========\n', datestr(now, 31));
    write_status(er, 'running', 'greedy/CELF');
    try
        run_greedy();
        fprintf('======== JOB DONE CELF  %s ========\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED CELF: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['CELF: ' ME.message]);
    end

    write_status(er, 'done', 'protocol v2 batch finished');
    fprintf('=== protocol v2 batch finished %s ===\n', datestr(now, 31));
    diary off;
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
