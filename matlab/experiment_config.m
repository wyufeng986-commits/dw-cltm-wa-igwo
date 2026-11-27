function spec = experiment_config(suite, dataset)
% Protocol v3. Results go to experiment_results_v3/.
% The 2026-09 files in experiment_results/ used a smaller budget and the
% pre-elite WA-IGWO; they stay untouched. experiment_results_v2/ is unused.
%
% Search budget matches the series paper on directed multiplex competitive LT:
% population 50, 150 iterations, 1000 Monte Carlo replicas per fitness call.
% The number reported in tables uses 10000 replicas, as in Kempe et al. (KDD 2003),
% Leskovec et al. (KDD 2007) and Ohsaka et al. (AAAI 2014).
% Thirty independent runs match the Wilcoxon protocol of the series paper and
% the recommendation in Derrac et al. (Swarm and Evolutionary Computation, 2011).
% Bucur and Iacca (EvoApplications 2016) note that 100 search replicas still leave
% a confidence interval of several nodes, so the previous search setting of 40–50
% replicas and the confirmation setting of 200–300 are not reused.
% Email uses the same budget as the other networks.
% WA-IGWO defaults are the elite_cross coefficients confirmed on Synthetic-DW.
    if nargin < 1 || isempty(suite)
        suite = 'main';
    end
    if nargin < 2
        dataset = '';
    end
    spec = struct();
    spec.base_seed = 20260906;
    spec.seed_frac = 0.05;
    spec.neg_frac = 0.05;
    spec.useParallel = true;
    spec.useAsync = false;
    spec.results_root = 'experiment_results_v3';
    spec.protocol = 'v3';
    spec.suite = suite;
    spec.dataset_name = dataset;
    switch suite
        case 'smoke'
            spec.pop_size = 12;
            spec.max_iter = 8;
            spec.n_mc = 15;
            spec.n_mc_final = 40;
            spec.n_runs = 2;
        case 'budget'
            % E2 keeps ten repeats per (network, fraction, method), as in the
            % original sweep table; search/final Monte Carlo match E1.
            spec.pop_size = 50;
            spec.max_iter = 150;
            spec.n_mc = 1000;
            spec.n_mc_final = 10000;
            spec.n_runs = 10;
        otherwise
            spec.pop_size = 50;
            spec.max_iter = 150;
            spec.n_mc = 1000;
            spec.n_mc_final = 10000;
            spec.n_runs = 30;
    end
end
