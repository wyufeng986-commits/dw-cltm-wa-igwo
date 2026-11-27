function packs = build_experiment_datasets()
    setup_path();
    raw = resolve_raw_dir();
    outDir = fileparts(mfilename('fullpath'));
    fprintf('Raw dir: %s\n', raw);
    packs = {};
    packs{end+1} = build_synthetic(outDir); %#ok<AGROW>
    fao = build_fao(raw, outDir);
    if ~isempty(fao), packs{end+1} = fao; end %#ok<AGROW>
    em = build_email(raw, outDir);
    if ~isempty(em), packs{end+1} = em; end %#ok<AGROW>
    bt = build_bitcoin(raw, outDir);
    if ~isempty(bt), packs{end+1} = bt; end %#ok<AGROW>
    fprintf('Built %d multiplex .mat files in %s\n', numel(packs), outDir);
end

function raw = resolve_raw_dir()
    here = fileparts(mfilename('fullpath'));
    matlabRoot = fileparts(here);
    projectRoot = fileparts(matlabRoot);
    candidates = {
        fullfile(projectRoot, 'data', 'raw')
        fullfile(matlabRoot, 'data', 'raw')
        };
    for i = 1:numel(candidates)
        if isfolder(fullfile(candidates{i}, 'fao_trade')) || ...
                isfolder(fullfile(candidates{i}, 'email_eu_temporal')) || ...
                isfolder(fullfile(candidates{i}, 'bitcoin_otc'))
            raw = candidates{i};
            return;
        end
    end
    raw = candidates{1};
end

function pack = build_synthetic(outDir)
    rng(20260906);
    n = 200;
    raw = {directed_ws(n, 3, 0.12), directed_ba(n, 2), directed_er(n, 0.035)};
    weighted = cell(1, 3);
    for l = 1:3
        A = raw{l};
        [i, j] = find(A);
        A = sparse(i, j, lognrnd(0, 1.2, numel(i), 1), n, n);
        weighted{l} = finalize_layer(A, true);
    end
    pack = save_pack(outDir, 'Synthetic_DW', weighted, {'WS', 'BA', 'ER'}, ...
        struct('source', 'synthetic', 'weight', 'LogNormal+log1p+colnorm'));
    binary = cellfun(@(A) column_normalize(spones(A)), raw, 'UniformOutput', false);
    save_pack(outDir, 'Synthetic_DW_binary', binary, {'WS', 'BA', 'ER'}, struct('binarized_from', 'Synthetic_DW'));
end

function pack = build_fao(raw, outDir)
    f = fullfile(raw, 'fao_trade', 'edges.csv');
    if ~isfile(f)
        fprintf('FAO raw missing: %s\n', f); pack = []; return;
    end
    rows = read_quad_csv(f);
    % source, target, weight, layer  (0-based ids)
    rows = rows(rows(:, 3) > 0 & rows(:, 1) ~= rows(:, 2), :);
    strength = accumarray(rows(:, 4) + 1, rows(:, 3), [], @sum);
    [~, ord] = sort(strength, 'descend');
    top = ord(1:min(4, numel(ord))) - 1;
    keep = ismember(rows(:, 4), top);
    rows = rows(keep, :);
    nodes = unique([rows(:, 1); rows(:, 2)]);
    mp = containers.Map(num2cell(nodes), num2cell(1:numel(nodes)));
    n = numel(nodes);
    layers = cell(1, numel(top));
    names = cell(1, numel(top));
    for t = 1:numel(top)
        ly = top(t);
        sub = rows(rows(:, 4) == ly, :);
        ii = zeros(size(sub, 1), 1); jj = ii; vv = sub(:, 3);
        for k = 1:size(sub, 1)
            ii(k) = mp(sub(k, 1));
            jj(k) = mp(sub(k, 2));
        end
        A = sparse(ii, jj, vv, n, n);
        A = finalize_layer(A, true);
        layers{t} = A;
        names{t} = fao_layer_name(raw, ly);
    end
    pack = save_pack(outDir, 'FAO_Top4', layers, names, struct('source', 'FAO/Netzschleuder', 'raw_layers', top));
    binary = cellfun(@(A) column_normalize(spones(A)), layers, 'UniformOutput', false);
    save_pack(outDir, 'FAO_Top4_binary', binary, names, struct('binarized_from', 'FAO_Top4'));
end

function pack = build_email(raw, outDir)
    f = fullfile(raw, 'email_eu_temporal', 'email-Eu-core-temporal.txt');
    if ~isfile(f)
        fprintf('Email raw missing\n'); pack = []; return;
    end
    ev = readmatrix(f, 'FileType', 'text');
    ev = ev(ev(:, 1) ~= ev(:, 2), :);
    nodes = unique([ev(:, 1); ev(:, 2)]);
    mp = containers.Map(num2cell(nodes), num2cell(1:numel(nodes)));
    n = numel(nodes);
    cuts = quantile(ev(:, 3), [1/3, 2/3]);
    layers = cell(1, 3);
    for b = 1:3
        if b == 1
            mask = ev(:, 3) <= cuts(1);
        elseif b == 2
            mask = ev(:, 3) > cuts(1) & ev(:, 3) <= cuts(2);
        else
            mask = ev(:, 3) > cuts(2);
        end
        sub = ev(mask, :);
        ii = zeros(size(sub, 1), 1); jj = ii;
        for k = 1:size(sub, 1)
            ii(k) = mp(sub(k, 1));
            jj(k) = mp(sub(k, 2));
        end
        A = sparse(ii, jj, ones(size(ii)), n, n);
        layers{b} = finalize_layer(A, true);
    end
    pack = save_pack(outDir, 'Email_EU_T3', layers, {'early', 'mid', 'late'}, ...
        struct('source', 'SNAP email-Eu-core-temporal'));
    binary = cellfun(@(A) column_normalize(spones(A)), layers, 'UniformOutput', false);
    save_pack(outDir, 'Email_EU_T3_binary', binary, {'early', 'mid', 'late'}, ...
        struct('binarized_from', 'Email_EU_T3'));
end

function pack = build_bitcoin(raw, outDir)
    f = fullfile(raw, 'bitcoin_otc', 'soc-sign-bitcoinotc.csv');
    if ~isfile(f)
        fprintf('Bitcoin raw missing\n'); pack = []; return;
    end
    ev = readmatrix(f);
    ev = ev(ev(:, 3) > 0 & ev(:, 1) ~= ev(:, 2), :);
    alln = [ev(:, 1); ev(:, 2)];
    [unq, ~, ic] = unique(alln);
    strength = accumarray(ic, [ev(:, 3); 0.25 * ev(:, 3)]);
    [~, sord] = sort(strength, 'descend');
    keepIds = unq(sord(1:min(700, numel(sord))));
    keepSet = containers.Map(num2cell(keepIds), num2cell(true(size(keepIds))));
    keepRow = false(size(ev, 1), 1);
    for r = 1:size(ev, 1)
        keepRow(r) = isKey(keepSet, ev(r, 1)) && isKey(keepSet, ev(r, 2));
    end
    ev = ev(keepRow, :);
    n = numel(keepIds);
    mp = containers.Map(num2cell(keepIds), num2cell(1:n));
    cuts = quantile(ev(:, 4), [1/3, 2/3]);
    layers = cell(1, 3);
    for b = 1:3
        if b == 1
            mask = ev(:, 4) <= cuts(1);
        elseif b == 2
            mask = ev(:, 4) > cuts(1) & ev(:, 4) <= cuts(2);
        else
            mask = ev(:, 4) > cuts(2);
        end
        sub = ev(mask, :);
        ii = zeros(size(sub, 1), 1); jj = ii; vv = sub(:, 3);
        for k = 1:size(sub, 1)
            ii(k) = mp(sub(k, 1));
            jj(k) = mp(sub(k, 2));
        end
        layers{b} = finalize_layer(mean_sparse(ii, jj, vv, n), false);
    end
    pack = save_pack(outDir, 'Bitcoin_OTC_T3', layers, {'early', 'mid', 'late'}, ...
        struct('source', 'SNAP bitcoin-otc', 'max_nodes', 700));
    binary = cellfun(@(A) column_normalize(spones(A)), layers, 'UniformOutput', false);
    save_pack(outDir, 'Bitcoin_OTC_T3_binary', binary, {'early', 'mid', 'late'}, ...
        struct('binarized_from', 'Bitcoin_OTC_T3'));
end

function A = mean_sparse(ii, jj, vv, n)
    if isempty(ii)
        A = sparse(n, n);
        return;
    end
    S = sparse(ii, jj, vv, n, n);
    C = sparse(ii, jj, 1, n, n);
    [i, j, s] = find(S);
    [~, ~, c] = find(C);
    A = sparse(i, j, s ./ max(c, 1), n, n);
end

function A = finalize_layer(A, doLog)
    n = size(A, 1);
    A = A - diag(diag(A));
    if doLog
        [i, j, v] = find(A);
        A = sparse(i, j, log1p(max(v, 0)), n, n);
    end
    A = column_normalize(A);
end

function pack = save_pack(outDir, name, layers, layer_names, meta)
    w = layer_weights_from_strength(layers);
    pack = struct();
    pack.name = name;
    pack.layers = layers;
    pack.layer_names = layer_names;
    pack.layer_weights = w;
    pack.n_nodes = size(layers{1}, 1);
    pack.n_layers = numel(layers);
    pack.meta = meta;
    save(fullfile(outDir, [name '.mat']), '-struct', 'pack');
    fprintf('  %s  N=%d L=%d E=%d\n', name, pack.n_nodes, pack.n_layers, ...
        sum(cellfun(@nnz, layers)));
end

function rows = read_quad_csv(path)
    fid = fopen(path, 'r');
    raw = textscan(fid, '%s', 'Delimiter', '\n', 'Whitespace', '');
    fclose(fid);
    lines = raw{1};
    rows = zeros(numel(lines), 4);
    n = 0;
    for i = 1:numel(lines)
        s = strtrim(lines{i});
        if isempty(s) || s(1) == '#' || s(1) == '%'
            continue;
        end
        parts = regexp(s, '[,\s]+', 'split');
        if numel(parts) < 4
            continue;
        end
        vals = [str2double(parts{1}), str2double(parts{2}), ...
            str2double(parts{3}), str2double(parts{4})];
        if any(isnan(vals))
            continue;
        end
        n = n + 1;
        rows(n, :) = vals;
    end
    rows = rows(1:n, :);
end

function name = fao_layer_name(raw, layerId)
    name = sprintf('commodity_%d', layerId);
    gp = fullfile(raw, 'fao_trade', 'gprops.csv');
    if ~isfile(gp)
        return;
    end
    txt = fileread(gp);
    key = sprintf('%d: ''', layerId);
    p = strfind(txt, key);
    if isempty(p)
        return;
    end
    a = p(1) + numel(key);
    b = a + find(txt(a:end) == '''', 1) - 2;
    if isempty(b)
        return;
    end
    name = strrep(txt(a:b), '_', ' ');
end

function A = directed_ws(n, k, p)
    i = []; j = [];
    for u = 1:n
        for d = 1:k
            v = mod(u - 1 + d, n) + 1;
            if rand() < p
                v = randi(n);
            end
            if u ~= v
                i(end+1) = u; j(end+1) = v; %#ok<AGROW>
            end
        end
    end
    A = sparse(i, j, 1, n, n);
    A = spones(A);
    A = A - diag(diag(A));
end

function A = directed_ba(n, m)
    i = []; j = [];
    for a = 1:m
        for b = a+1:m
            i = [i, a, b]; j = [j, b, a]; %#ok<AGROW>
        end
    end
    stub = 1:m;
    for new = m+1:n
        chosen = [];
        while numel(chosen) < m
            t = stub(randi(numel(stub)));
            if ~ismember(t, chosen)
                chosen(end+1) = t; %#ok<AGROW>
            end
        end
        for t = chosen
            i(end+1) = new; j(end+1) = t; %#ok<AGROW>
            stub = [stub, new, t]; %#ok<AGROW>
        end
    end
    A = spones(sparse(i, j, 1, n, n));
    A = A - diag(diag(A));
end

function A = directed_er(n, p)
    A = sprand(n, n, p);
    A = spones(A);
    A = A - diag(diag(A));
end
