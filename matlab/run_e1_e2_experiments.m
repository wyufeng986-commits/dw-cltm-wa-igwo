function run_e1_e2_experiments()
% Formal E1 (main comparison) and E2 (budget sweep) for the elite-set
% WA-IGWO. Writes only under experiment_results_v3/. Does not touch
% experiment_results/ (2026-09 tables) or the Synthetic-DW tune folders.
%
%   matlab -batch "run_e1_e2_experiments"
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('main', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    stamp = datestr(now, 'yyyymmdd_HHMMSS');
    diary(fullfile(logDir, ['e1_e2_' stamp '.log']));
    diary on;
    write_status(er, 'running', 'E1/E2 start');
    fprintf('=== E1+E2 protocol %s start %s ===\n', spec.protocol, datestr(now, 31));
    fprintf('pop=%d  iter=%d  searchMC=%d  finalMC=%d  runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('results: %s\n', er);
    fprintf('WA-IGWO defaults: elite_cross (p_set=0.75, temp0=1.2)\n');

    jobs = {
        'main', 'Synthetic_DW'
        'main', 'FAO_Top4'
        'main', 'Bitcoin_OTC_T3'
        'main', 'Email_EU_T3'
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

    write_status(er, 'done', 'E1+E2 finished');
    fprintf('=== E1+E2 finished %s ===\n', datestr(now, 31));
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
