function result = PSO_IM(A_list, w, k, S_neg, opts)
    N = size(A_list{1}, 1);
    pop = opts.pop_size;
    T = opts.max_iter;
    n_mc = opts.n_mc;
    usePar = true;
    if isfield(opts, 'useParallel'), usePar = opts.useParallel; end
    rng(opts.rng_seed);
    w_in = 0.7; c1 = 1.5; c2 = 1.5;
    pos = rand(pop, N);
    vel = (rand(pop, N) - 0.5) * 0.2;
    pbest = pos;
    pfit = -inf(pop, 1);
    n_eval = 0;
    best_fit = -inf;
    best_seeds = [];
    gbest = pos(1, :);
    curve = [];
    for t = 0:T
        for i = 1:pop
            cand = DecodeSeedSet(pos(i, :), k, S_neg);
            f = eval_sigma(A_list, w, cand, S_neg, n_mc, usePar, false);
            n_eval = n_eval + 1;
            if f >= pfit(i)
                pfit(i) = f; pbest(i, :) = pos(i, :);
            end
            if f > best_fit
                best_fit = f; best_seeds = cand; gbest = pos(i, :);
            end
        end
        curve(end + 1) = best_fit; %#ok<AGROW>
        if t == T
            break;
        end
        r1 = rand(pop, N); r2 = rand(pop, N);
        vel = w_in * vel + c1 * r1 .* (pbest - pos) + c2 * r2 .* (gbest - pos);
        pos = min(1, max(0, pos + vel));
        fprintf('PSO  %d/%d  best=%.3f\n', t + 1, T, best_fit);
    end
    result = struct('seeds', sort(best_seeds(:)'), 'fitness', best_fit, 'curve', curve, 'n_eval', n_eval);
end
