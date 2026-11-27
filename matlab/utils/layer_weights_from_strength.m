function w = layer_weights_from_strength(A_list)
    L = numel(A_list);
    s = zeros(1, L);
    for l = 1:L
        s(l) = sqrt(max(full(sum(nonzeros(A_list{l}))), 0));
    end
    if sum(s) <= 0
        w = ones(1, L) / L;
    else
        w = s / sum(s);
    end
end
