function seedSet = DecodeSeedSet(pos, k, forbidNodes)
    if nargin < 3
        forbidNodes = [];
    end
    pos = pos(:)';
    N = numel(pos);
    [~, order] = sort(pos, 'descend');
    if ~isempty(forbidNodes)
        ban = false(1, N);
        ban(forbidNodes(:)) = true;
        order = order(~ban(order));
    end
    take = min(k, numel(order));
    seedSet = sort(order(1:take));
end
