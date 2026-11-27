function idx = randpick(pool, k)
    pool = pool(:)';
    k = min(k, numel(pool));
    idx = pool(randperm(numel(pool), k));
end
