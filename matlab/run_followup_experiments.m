function run_followup_experiments()
% Server entry for the four suites left out of run_paper_experiments.
% Launch from the matlab directory, after the v2 main batch has finished:
%   matlab -batch "run_followup_experiments"
%
% Does not write into experiment_results/. Existing run_*.mat files are skipped,
% so a stopped job can be launched again.
%
% Order and expected new files, all under experiment_results_v2/:
%   1. algorithm_ablation   4 networks x 6 variants x 30 runs = 720
%      Full, noI1, noI2, noI3, noI4, noI5. Same budget as main.
%      Full repeats the main WA-IGWO search; the other five turn one step off.
%   2. layer_weight         FAO_Top4 and Synthetic_DW only
%      2 networks x 3 schemes x 2 algorithms x 30 runs = 360
%      Schemes: strength (paper), uniform, edges (sqrt of edge count).
%      The antagonist stays the main-table opponent.
%   3. antagonist           4 networks x 3 sizes x 3 algorithms x 30 runs = 1080
%      k_P/N stays 0.05. k_N/N is 0.03, 0.05, or 0.08.
%      Ranking is the same layer-weighted out-strength as the main table.
%   4. async_eval           4 networks x 8 algorithms x 30 runs = 960
%      Re-evaluates the finished main seeds with asynchronous updates.
%      No new search. Needs experiment_results_v2/main/.
%
% Most of the time is the grey-wolf search in (1) and the WA-IGWO half of (2) and (3).
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('main', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    diary(fullfile(logDir, ['followup_' datestr(now, 'yyyymmdd_HHMMSS') '.log']));
    diary on;
    fprintf('=== follow-up batch start %s ===\n', datestr(now, 31));
    fprintf('pop=%d  iter=%d  searchMC=%d  finalMC=%d  runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('results: %s\n', er);
    write_status(er, 'running', 'follow-up batch');

    jobs = {'algorithm_ablation', 'layer_weight_antagonist', 'async_eval'};
    for i = 1:numel(jobs)
        tag = jobs{i};
        fprintf('\n======== JOB %d/%d  %s  %s ========\n', i, numel(jobs), tag, datestr(now, 31));
        write_status(er, 'running', sprintf('JOB %d/%d %s', i, numel(jobs), tag));
        try
            switch tag
                case 'algorithm_ablation'
                    run_main('algorithm_ablation', 'all');
                case 'layer_weight_antagonist'
                    run_e4_e6();
                case 'async_eval'
                    run_async_eval();
            end
            fprintf('======== JOB DONE %s  %s ========\n', tag, datestr(now, 31));
        catch ME
            fprintf(2, 'FAILED %s: %s\n', tag, getReport(ME, 'extended'));
            write_status(er, 'error', sprintf('%s: %s', tag, ME.message));
        end
    end

    write_status(er, 'done', 'follow-up batch finished');
    fprintf('=== follow-up batch finished %s ===\n', datestr(now, 31));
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
