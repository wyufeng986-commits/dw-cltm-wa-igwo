function result = GA_IM(A_list, w, k, S_neg, opts)
    N = size(A_list{1}, 1);
    popn = opts.pop_size;
    T = opts.max_iter;
    n_mc = opts.n_mc;
    usePar = true;
    if isfield(opts, 'useParallel'), usePar = opts.useParallel; end
    rng(opts.rng_seed);
    ban = false(1, N); ban(S_neg) = true;
    pool = find(~ban);
    pop = zeros(popn, k);
    for i = 1:popn
        pop(i, :) = sort(randpick(pool, k));
    end
    fit = zeros(popn, 1);
    n_eval = 0;
    for i = 1:popn
        fit(i) = eval_sigma(A_list, w, pop(i, :), S_neg, n_mc, usePar, false);
        n_eval = n_eval + 1;
    end
    [best_fit, ib] = max(fit);
    best = pop(ib, :);
    curve = best_fit;
    for t = 1:T
        newpop = zeros(popn, k);
        newpop(1, :) = best;
        for i = 2:popn
            p1 = pop(tourney(fit), :);
            p2 = pop(tourney(fit), :);
            if rand() < 0.8
                child = crossover_repair(p1, p2, pool, k);
            else
                child = p1;
            end
            if rand() < 0.15
                child = mutate_one(child, pool);
            end
            newpop(i, :) = sort(child);
        end
        pop = newpop;
        for i = 1:popn
            fit(i) = eval_sigma(A_list, w, pop(i, :), S_neg, n_mc, usePar, false);
            n_eval = n_eval + 1;
            if fit(i) > best_fit
                best_fit = fit(i); best = pop(i, :);
            end
        end
        curve(end + 1) = best_fit; %#ok<AGROW>
        fprintf('GA  %d/%d  best=%.3f\n', t, T, best_fit);
    end
    result = struct('seeds', sort(best(:)'), 'fitness', best_fit, 'curve', curve, 'n_eval', n_eval);
end

function i = tourney(fit)
    idx = randperm(numel(fit), min(3, numel(fit)));
    [~, j] = max(fit(idx));
    i = idx(j);
end

function child = crossover_repair(p1, p2, pool, k)
    cut = randi([1, k - 1]);
    child = unique([p1(1:cut), p2(cut+1:end)]);
    extra = setdiff(pool, child, 'stable');
    extra = extra(randperm(numel(extra)));
    while numel(child) < k && ~isempty(extra)
        child(end + 1) = extra(1); %#ok<AGROW>
        extra(1) = [];
    end
    if numel(child) > k
        child = child(randperm(numel(child), k));
    end
end

function c = mutate_one(c, pool)
    extra = setdiff(pool, c);
    if isempty(extra)
        return;
    end
    drop = randi(numel(c));
    c(drop) = extra(randi(numel(extra)));
    c = sort(c);
end
