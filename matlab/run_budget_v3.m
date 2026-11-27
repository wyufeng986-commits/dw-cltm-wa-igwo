function run_budget_v3()
% Budget sweep under protocol v3. Writes only experiment_results_v3/budget/.
% Fractions k_P/N in {0.02, 0.03, 0.05, 0.08, 0.10}, k_N fixed at 0.05N.
% Methods: WA-IGWO (elite_cross defaults), GWO, Strength, Degree.
% Ten runs per cell, matching the sweep table. Search budget matches the
% main comparison: population 50, 150 iterations, 1000 search replicas,
% 10000 confirmation replicas.
%
%   matlab -batch "run_budget_v3"
    setup_path();
    root = fileparts(mfilename('fullpath'));
    spec = experiment_config('budget', '');
    er = fullfile(root, spec.results_root);
    logDir = fullfile(er, 'logs');
    if ~exist(logDir, 'dir'), mkdir(logDir); end
    stamp = datestr(now, 'yyyymmdd_HHMMSS');
    diary(fullfile(logDir, ['budget_' stamp '.log']));
    diary on;
    fprintf('=== budget sweep protocol %s  %s ===\n', spec.protocol, datestr(now, 31));
    fprintf('pop=%d iter=%d searchMC=%d finalMC=%d runs=%d\n', ...
        spec.pop_size, spec.max_iter, spec.n_mc, spec.n_mc_final, spec.n_runs);
    fprintf('fracs=0.02 0.03 0.05 0.08 0.10  kN=0.05N\n');
    fprintf('methods=WA-IGWO GWO Strength Degree\n');
    fprintf('results: %s\n', fullfile(er, 'budget'));
    write_status(er, 'running', 'budget start');
    try
        run_main('budget', 'all');
        write_status(er, 'done', 'budget finished');
        fprintf('=== budget sweep finished %s ===\n', datestr(now, 31));
    catch ME
        fprintf(2, 'FAILED budget: %s\n', getReport(ME, 'extended'));
        write_status(er, 'error', ['budget: ' ME.message]);
    end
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
