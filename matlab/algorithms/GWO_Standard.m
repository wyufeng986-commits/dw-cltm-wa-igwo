function result = GWO_Standard(A_list, w, k, S_neg, opts)
    N = size(A_list{1}, 1);
    pop = opts.pop_size;
    T = opts.max_iter;
    n_mc = opts.n_mc;
    usePar = true;
    if isfield(opts, 'useParallel'), usePar = opts.useParallel; end
    rng(opts.rng_seed);
    X = rand(pop, N);
    seeds = cell(pop, 1);
    fit = zeros(pop, 1);
    n_eval = 0;
    for i = 1:pop
        seeds{i} = DecodeSeedSet(X(i, :), k, S_neg);
        fit(i) = eval_sigma(A_list, w, seeds{i}, S_neg, n_mc, usePar, false);
        n_eval = n_eval + 1;
    end
    [best_fit, ib] = max(fit);
    best_seeds = seeds{ib};
    curve = best_fit;
    for t = 1:T
        [~, ord] = sort(fit, 'descend');
        alpha = X(ord(1), :); beta = X(ord(2), :); delta = X(ord(min(3, pop)), :);
        a = 2 * (1 - t / T);
        for i = 1:pop
            x = (gwo_one(X(i, :), alpha, a) + gwo_one(X(i, :), beta, a) + gwo_one(X(i, :), delta, a)) / 3;
            x = min(1, max(0, x));
            cand = DecodeSeedSet(x, k, S_neg);
            fnew = eval_sigma(A_list, w, cand, S_neg, n_mc, usePar, false);
            n_eval = n_eval + 1;
            if fnew >= fit(i)
                X(i, :) = x; seeds{i} = cand; fit(i) = fnew;
                if fnew > best_fit
                    best_fit = fnew; best_seeds = cand;
                end
            end
        end
        curve(end + 1) = best_fit; %#ok<AGROW>
        fprintf('GWO  %d/%d  best=%.3f\n', t, T, best_fit);
    end
    result = struct('seeds', sort(best_seeds(:)'), 'fitness', best_fit, 'curve', curve, 'n_eval', n_eval);
end

function xj = gwo_one(x, leader, a)
    n = numel(x);
    A = 2 * a * rand(1, n) - a;
    C = 2 * rand(1, n);
    xj = leader - A .* abs(C .* leader - x);
end
