function res = run_named_algo(name, pack, kP, S_neg, opts)
    if isfield(opts, 'rng_seed') && ~isempty(opts.rng_seed)
        rng(opts.rng_seed);
    end
    A = pack.layers;
    w = pack.layer_weights;
    switch name
        case 'WA-IGWO'
            res = WA_IGWO(A, w, kP, S_neg, opts);
        case 'GWO'
            res = GWO_Standard(A, w, kP, S_neg, opts);
        case 'PSO'
            res = PSO_IM(A, w, kP, S_neg, opts);
        case 'GA'
            res = GA_IM(A, w, kP, S_neg, opts);
        case 'CELF'
            res = CELF_Greedy(A, w, kP, S_neg, opts);
        otherwise
            nmc = opts.n_mc;
            usePar = true;
            if isfield(opts, 'useParallel'), usePar = opts.useParallel; end
            res = HeuristicSeeds(name, A, w, kP, S_neg, nmc, usePar);
    end
end
