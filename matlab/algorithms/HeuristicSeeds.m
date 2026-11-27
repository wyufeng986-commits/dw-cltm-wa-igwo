function result = HeuristicSeeds(name, A_list, w, k, S_neg, n_mc, useParallel)
    scores = ComputeWeightedScores(A_list, w);
    switch lower(name)
        case {'strength', 'wstrength'}
            sc = scores.out_strength;
        case {'degree', 'dc'}
            sc = scores.out_degree;
        case {'pagerank', 'pr'}
            sc = scores.pagerank;
        case 'random'
            result = random_best(A_list, w, k, S_neg, n_mc, useParallel);
            return;
        otherwise
            error('HeuristicSeeds:Unknown', 'Unknown heuristic %s', name);
    end
    sc(S_neg) = -inf;
    [~, ord] = sort(sc, 'descend');
    seeds = sort(ord(1:k));
    [f, ~] = eval_sigma(A_list, w, seeds, S_neg, n_mc, useParallel, false);
    result = struct('seeds', seeds, 'fitness', f, 'curve', f, 'n_eval', 1);
end

function result = random_best(A_list, w, k, S_neg, n_mc, useParallel)
    N = size(A_list{1}, 1);
    ban = false(1, N); ban(S_neg) = true;
    pool = find(~ban);
    best_f = -inf; best_s = [];
    for t = 1:30
        s = sort(randpick(pool, min(k, numel(pool))));
        f = eval_sigma(A_list, w, s, S_neg, n_mc, useParallel, false);
        if f > best_f
            best_f = f; best_s = s;
        end
    end
    result = struct('seeds', best_s, 'fitness', best_f, 'curve', best_f, 'n_eval', 30);
end
