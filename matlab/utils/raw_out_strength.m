function s = raw_out_strength(A_list)
    % Paper Eq. (strength): sum_l sum_v A_uv^(l), no layer mixing.
    N = size(A_list{1}, 1);
    s = zeros(1, N);
    for l = 1:numel(A_list)
        s = s + full(sum(A_list{l}, 2))';
    end
end
