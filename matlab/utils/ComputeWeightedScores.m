function S = ComputeWeightedScores(A_list, w)
    A = merge_layers(A_list, w);
    S.out_strength = full(sum(A, 2))';
    S.in_strength = full(sum(A, 1));
    S.out_degree = zeros(1, size(A, 1));
    L = numel(A_list);
    N = size(A, 1);
    layer_out = zeros(L, N);
    for l = 1:L
        layer_out(l, :) = full(sum(A_list{l}, 2))';
        S.out_degree = S.out_degree + full(sum(spones(A_list{l}), 2))';
    end
    boost = 1 + log1p(S.in_strength(:));
    Dboost = spdiags(boost, 0, N, N);
    S.wip = zeros(1, N);
    for l = 1:L
        Al = A_list{l};
        if nnz(Al) == 0
            continue;
        end
        S.wip = S.wip + w(l) * full(sum(Al * Dboost, 2))';
    end
    num = sum(layer_out, 1).^2;
    den = L * sum(layer_out.^2, 1) + 1e-12;
    S.align = num ./ den;
    S.gini = edge_weight_gini(A_list);
    S.pagerank = weighted_pagerank(A);
end

function g = edge_weight_gini(A_list)
    vals = [];
    for l = 1:numel(A_list)
        v = nonzeros(A_list{l});
        vals = [vals; v(v > 0)]; %#ok<AGROW>
    end
    if numel(vals) < 2
        g = 0;
        return;
    end
    x = sort(vals);
    n = numel(x);
    idx = (1:n)';
    g = (2 * sum(idx .* x) / (n * sum(x))) - (n + 1) / n;
end

function pr = weighted_pagerank(A, damping, max_iter, tol)
    if nargin < 2, damping = 0.85; end
    if nargin < 3, max_iter = 80; end
    if nargin < 4, tol = 1e-8; end
    n = size(A, 1);
    row = full(sum(A, 2));
    row(row == 0) = 1;
    P = spdiags(1 ./ row, 0, n, n) * A;
    x = ones(n, 1) / n;
    teleport = (1 - damping) / n;
    for it = 1:max_iter
        x_new = damping * (P' * x) + teleport;
        if norm(x_new - x, 1) < tol
            x = x_new;
            break;
        end
        x = x_new;
    end
    pr = x';
end
