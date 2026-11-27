function A = merge_layers(A_list, w)
    A = w(1) * A_list{1};
    for l = 2:numel(A_list)
        A = A + w(l) * A_list{l};
    end
end
