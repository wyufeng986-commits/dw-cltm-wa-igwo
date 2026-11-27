function result = WA_IGWO(A_list, w, k, S_neg, opts)
    % Weight-aware GWO. Leaders are decoded seed sets.
    % The archived best set is written back every generation, a worse set
    % replaces a wolf only by a cooling Metropolis test, and duplicate
    % decodes spend their evaluation on a WIP-biased swap of the archive.
    N = size(A_list{1}, 1);
    pop = opts.pop_size;
    T = opts.max_iter;
    n_mc = opts.n_mc;
    usePar = getfield_def(opts, 'useParallel', true);
    disable = getfield_def(opts, 'disable', {});
    rng(opts.rng_seed);

    scores = ComputeWeightedScores(A_list, w);
    wip = scores.wip;
    wip_n = unit_scale(wip);
    align_n = unit_scale(scores.align);
    pr_n = unit_scale(scores.pagerank);
    gini = scores.gini;
    c = merge_coeff(getfield_def(opts, 'coeff', struct()));
    if any(strcmp(disable, 'I2'))
        pexp = 1;
    else
        pexp = c.p0 + c.p1 * (1 - gini);
    end

    X = rand(pop, N);
    if ~any(strcmp(disable, 'I1'))
        n1 = round(pop * c.pop1);
        n2 = round(pop * c.pop2);
        for i = 1:n1
            X(i, :) = min(1, max(0, c.lambda_w * wip_n + c.lambda_a * align_n + c.lambda_u * rand(1, N)));
        end
        for i = n1+1:n1+n2
            mix = rand();
            X(i, :) = min(1, max(0, mix * pr_n + (1 - mix) * wip_n + c.mu * rand(1, N)));
        end
    end

    seeds = cell(pop, 1);
    fit = zeros(pop, 1);
    n_eval = 0;
    arch_s = cell(0, 1);
    arch_f = [];
    for i = 1:pop
        seeds{i} = DecodeSeedSet(X(i, :), k, S_neg);
        fit(i) = eval_sigma(A_list, w, seeds{i}, S_neg, n_mc, usePar, false);
        n_eval = n_eval + 1;
        X(i, :) = keys_from_seeds(seeds{i}, N);
        [arch_s, arch_f] = remember_set(arch_s, arch_f, seeds{i}, fit(i), 6);
    end
    [best_fit, ib] = max(fit);
    best_seeds = seeds{ib};
    best_fit = eval_sigma(A_list, w, best_seeds, S_neg, n_mc, usePar, false);
    n_eval = n_eval + 1;
    [arch_s, arch_f] = remember_set(arch_s, arch_f, best_seeds, best_fit, 8);

    curve = best_fit;
    for t = 1:T
        X(1, :) = keys_from_seeds(best_seeds, N);
        seeds{1} = best_seeds;
        fit(1) = best_fit;
        alpha = X(1, :);
        [beta, delta] = second_leaders(X, fit);
        a = c.a0 * (1 - t / T)^pexp;
        temp = c.temp0 * (1 - t / T);
        seen = containers.Map('KeyType', 'char', 'ValueType', 'double');
        seen(set_key(best_seeds)) = best_fit;
        chal = best_seeds;
        chal_f = -inf;

        for i = 1:pop
            if i == 1
                cand = explore_swap(best_seeds, wip, S_neg, N);
            elseif rand() < c.p_set
                parent = seeds{tourney_index(fit)};
                cand = set_crossover(best_seeds, parent, k, wip, S_neg, N);
            else
                x = hunt_step(X(i, :), alpha, beta, delta, a, wip_n, disable, c);
                x = min(1, max(0, x));
                cand = DecodeSeedSet(x, k, S_neg);
                if ~any(strcmp(disable, 'I4')) && rand() < c.p_align
                    cand = align_mutate(cand, scores.align, wip, S_neg, N, c.kappa);
                end
                if ~any(strcmp(disable, 'I5')) && rand() < c.p_wip
                    cand = wip_local(cand, wip, S_neg, N);
                end
            end
            cand = sort(cand(:)');
            key = set_key(cand);
            if i ~= 1 && (isequal(cand, seeds{i}) || isKey(seen, key))
                cand = explore_swap(best_seeds, wip, S_neg, N);
                key = set_key(cand);
            end

            fnew = eval_sigma(A_list, w, cand, S_neg, n_mc, usePar, false);
            n_eval = n_eval + 1;
            seen(key) = fnew;
            if fnew > chal_f
                chal_f = fnew;
                chal = cand;
            end
            if i == 1
                continue;
            end

            accept = fnew >= fit(i);
            if ~accept && temp > 0
                accept = rand() < exp((fnew - fit(i)) / temp);
            end
            if accept
                X(i, :) = keys_from_seeds(cand, N);
                seeds{i} = cand;
                fit(i) = fnew;
            end
        end

        if ~isequal(chal, best_seeds)
            n_cmp = 2 * n_mc;
            f_ch = eval_sigma(A_list, w, chal, S_neg, n_cmp, usePar, false);
            f_inc = eval_sigma(A_list, w, best_seeds, S_neg, n_cmp, usePar, false);
            n_eval = n_eval + 2;
            [arch_s, arch_f] = remember_set(arch_s, arch_f, chal, f_ch, 12);
            [arch_s, arch_f] = remember_set(arch_s, arch_f, best_seeds, f_inc, 12);
            if f_ch > f_inc
                best_fit = f_ch;
                best_seeds = chal;
            else
                best_fit = f_inc;
            end
        end
        curve(end + 1) = best_fit; %#ok<AGROW>
        fprintf('WA-IGWO  %d/%d  best=%.3f  archive_eval=%d\n', t, T, best_fit, n_eval);
    end

    [arch_s, arch_f] = remember_set(arch_s, arch_f, best_seeds, best_fit, 12);
    n_pick = n_mc;
    if isfield(opts, 'n_mc_final') && ~isempty(opts.n_mc_final) && opts.n_mc_final > n_mc
        n_pick = opts.n_mc_final;
    end
    if ~isempty(arch_s)
        fres = zeros(1, numel(arch_s));
        for i = 1:numel(arch_s)
            fres(i) = eval_sigma(A_list, w, arch_s{i}, S_neg, n_pick, usePar, false);
            n_eval = n_eval + 1;
        end
        [best_fit, ib] = max(fres);
        best_seeds = arch_s{ib};
    end

    result = struct('seeds', sort(best_seeds(:)'), 'fitness', best_fit, ...
        'curve', curve, 'n_eval', n_eval, 'coeff', c);
end

function [beta, delta] = second_leaders(X, fit)
    [~, ord] = sort(fit, 'descend');
    others = ord(ord ~= 1);
    if isempty(others)
        beta = X(1, :);
        delta = X(1, :);
        return;
    end
    beta = X(others(1), :);
    delta = X(others(min(2, numel(others))), :);
end

function x = keys_from_seeds(seeds, N)
    x = zeros(1, N);
    if ~isempty(seeds)
        x(seeds) = 1;
    end
end

function key = set_key(seeds)
    key = sprintf('%d,', seeds);
end

function [arch_s, arch_f] = remember_set(arch_s, arch_f, cand, f, cap)
    cand = sort(cand(:)');
    for i = 1:numel(arch_s)
        if isequal(arch_s{i}, cand)
            arch_f(i) = max(arch_f(i), f);
            return;
        end
    end
    arch_s = [arch_s; {cand}]; %#ok<AGROW>
    arch_f = [arch_f, f]; %#ok<AGROW>
    if numel(arch_f) > cap
        [~, drop] = min(arch_f);
        arch_s(drop) = [];
        arch_f(drop) = [];
    end
end

function cand = set_crossover(s1, s2, k, wip, forbid, N)
    s1 = strip_forbid(s1, forbid);
    s2 = strip_forbid(s2, forbid);
    both = intersect(s1, s2);
    only = setdiff(unique([s1, s2]), both);
    if numel(both) >= k
        cand = wsample_wor(both, wip(both), k);
        cand = sort(cand);
        return;
    end
    cand = both;
    need = k - numel(cand);
    if need > 0 && ~isempty(only)
        take = min(need, numel(only));
        cand = [cand, wsample_wor(only, wip(only), take)];
        need = k - numel(cand);
    end
    if need > 0
        used = false(1, N);
        used(forbid) = true;
        used(cand) = true;
        pool = find(~used);
        if ~isempty(pool)
            cand = [cand, wsample_wor(pool, wip(pool), min(need, numel(pool)))];
        end
    end
    cand = sort(cand);
end

function cand = explore_swap(seeds, wip, forbid, N)
    seeds = strip_forbid(seeds, forbid);
    if isempty(seeds)
        cand = seeds;
        return;
    end
    if rand() < 0.5
        [~, id] = min(wip(seeds));
    else
        id = randi(numel(seeds));
    end
    drop = seeds(id);
    used = false(1, N);
    used(forbid) = true;
    used(seeds) = true;
    pool = find(~used);
    if isempty(pool)
        cand = sort(seeds);
        return;
    end
    score = max(wip(pool), 0);
    score = score - min(score) + 1e-6;
    add = pool(randsample_weighted(score .^ 1.5 / sum(score .^ 1.5)));
    cand = sort([seeds(seeds ~= drop), add]);
end

function s = strip_forbid(s, forbid)
    s = s(:)';
    if ~isempty(forbid)
        s = s(~ismember(s, forbid));
    end
end

function picked = wsample_wor(pool, score, k)
    pool = pool(:)';
    score = max(score(:)', 0);
    nTake = min(k, numel(pool));
    picked = zeros(1, nTake);
    for t = 1:nTake
        if sum(score) <= 0
            score = ones(size(score));
        end
        j = randsample_weighted(score / sum(score));
        picked(t) = pool(j);
        pool(j) = [];
        score(j) = [];
    end
end

function i = tourney_index(fit)
    idx = randperm(numel(fit), min(3, numel(fit)));
    [~, j] = max(fit(idx));
    i = idx(j);
end

function x = hunt_step(x, alpha, beta, delta, a, wip_n, disable, c)
    n = numel(x);
    x1 = leader_step(x, alpha, a, n);
    x2 = leader_step(x, beta, a, n);
    x3 = leader_step(x, delta, a, n);
    if any(strcmp(disable, 'I3'))
        x = (x1 + x2 + x3) / 3;
        return;
    end
    wa = c.w0 + c.w1 * wip_n;
    wb = c.w_beta * ones(1, n);
    wd = c.w_delta * ones(1, n);
    x = (wa .* x1 + wb .* x2 + wd .* x3) ./ (wa + wb + wd);
end

function xj = leader_step(x, leader, a, n)
    r1 = rand(1, n);
    r2 = rand(1, n);
    A = 2 * a * r1 - a;
    C = 2 * r2;
    xj = leader - A .* abs(C .* leader - x);
end

function cand = align_mutate(seeds, align, wip, forbid, N, kappa)
    if isempty(seeds)
        cand = seeds;
        return;
    end
    [~, id] = min(align(seeds));
    drop = seeds(id);
    used = false(1, N);
    used(forbid) = true;
    used(seeds) = true;
    pool = find(~used);
    if isempty(pool)
        cand = seeds;
        return;
    end
    score = align(pool) .* (kappa + unit_scale(wip(pool)));
    score = max(score, 1e-12);
    score = score / sum(score);
    add = pool(randsample_weighted(score));
    cand = sort([seeds(seeds ~= drop), add]);
end

function cand = wip_local(seeds, wip, forbid, N)
    if isempty(seeds)
        cand = seeds;
        return;
    end
    [~, id] = min(wip(seeds));
    drop = seeds(id);
    used = false(1, N);
    used(forbid) = true;
    used(seeds) = true;
    pool = find(~used);
    if isempty(pool)
        cand = seeds;
        return;
    end
    [~, j] = max(wip(pool));
    cand = sort([seeds(seeds ~= drop), pool(j)]);
end

function idx = randsample_weighted(p)
    u = rand();
    c = cumsum(p(:)');
    idx = find(c >= u, 1, 'first');
    if isempty(idx)
        idx = numel(p);
    end
end

function c = merge_coeff(over)
    c = struct( ...
        'pop1', 0.50, 'pop2', 0.25, ...
        'lambda_w', 0.60, 'lambda_a', 0.40, 'lambda_u', 0.15, 'mu', 0.10, ...
        'p0', 0.55, 'p1', 0.70, 'a0', 2, ...
        'p_align', 0.20, 'p_wip', 0.15, 'tau', 0.85, 'q0', 0.15, ...
        'w0', 0.50, 'w1', 0.35, 'w_beta', 0.30, 'w_delta', 0.20, ...
        'kappa', 0.5, 'p_set', 0.75, 'temp0', 1.2);
    if ~isstruct(over)
        return;
    end
    names = fieldnames(over);
    for i = 1:numel(names)
        c.(names{i}) = over.(names{i});
    end
end

function v = getfield_def(s, name, default)
    if isfield(s, name) && ~isempty(s.(name))
        v = s.(name);
    else
        v = default;
    end
end
