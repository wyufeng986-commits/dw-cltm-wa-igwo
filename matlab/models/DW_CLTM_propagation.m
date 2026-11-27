function [avg_pos, avg_neg] = DW_CLTM_propagation(A_in, S_pos, S_neg, MC, useParallel, opts)
    % DW_CLTM_PROPAGATION 有向加权多层竞争线性阈值（MATLAB + C++ MEX）
    %
    % 约定: A(i,j) 为节点 i 对 j 的有向影响权重（已完成 log1p / 列归一化）。
    % 耗时蒙特卡洛走 cltm_mc_mex（OpenMP）；无 MEX 时回退 CSR parfor。
    % 环境变量 DWIM_CLTM_BACKEND = mex | csr | legacy
    %
    % 其余语义与第二篇 CLTM_propagation 对齐，便于混编复用同一 C++ 内核。
    %
    % 单层模式:
    %   A_in: N×N 稀疏矩阵，A(i,j) 表示节点 i 对节点 j 的有向影响权重
    %   接收方 j 的积极(消极)输入为 sum_i A(i,j)*I{state(i)=+1(-1)}
    %
    % 多层模式:
    %   A_in 为 cell{1×L}，每层为 N×N（与单层相同约定），总输入为
    %       sum_l w_l * (A_l' * v)，层权 w_l 默认与各层非零边数成比例（由数据决定）
    %
    % 可选 opts 字段:
    %   useAsync (logical, default false) — true 时在每一轮扫描内按随机顺序逐个
    %       更新节点状态；false 为同步并行更新
    %   layerWeights (1×L double, 仅多层) — 自定义层权，自动归一化为和为 1
    %
    % 加速后端 (环境变量 MOIM_CLTM_BACKEND):
    %   mex     — C++ MEX + OpenMP（默认，若已编译；不走 parfor，因 threads 池禁止 MEX）
    %   csr     — MATLAB CSR 邻接表 + 原有 parfor
    %   legacy  — 原始稀疏矩阵实现 + 原有 parfor（对照用）
    %
    % 向后兼容: 仅传入前 5 个参数时，opts 缺省等价于 useAsync=false

    if nargin < 5
        useParallel = false;
    end
    if nargin < 6 || isempty(opts)
        opts = struct();
    end
    if ~isfield(opts, 'useAsync') || isempty(opts.useAsync)
        opts.useAsync = false;
    end

    if iscell(A_in)
        N = size(A_in{1}, 1);
        A_list = A_in;
        L = numel(A_list);
        if isfield(opts, 'layerWeights') && ~isempty(opts.layerWeights)
            w = opts.layerWeights(:)';
            w = w / sum(w);
        else
            ec = zeros(1, L);
            for l = 1:L
                ec(l) = nnz(A_list{l});
            end
            if sum(ec) <= 0
                w = ones(1, L) / L;
            else
                w = ec / sum(ec);
            end
        end
    else
        N = size(A_in, 1);
        A_list = {A_in};
        w = 1;
    end

    seed_state = zeros(N, 1);
    S_pos = S_pos(:);
    S_neg = S_neg(:);
    seed_state(S_pos) = 1;
    seed_state(S_neg) = -1;

    backend = resolve_cltm_backend();
    persistent printed_backend
    if isempty(printed_backend)
        fprintf('DW-CLTM backend: %s | parallel=%d | async=%d | MC=%d | N=%d\n', ...
            backend, useParallel, opts.useAsync, MC, N);
        printed_backend = backend;
    elseif ~strcmp(printed_backend, backend)
        fprintf('CLTM backend switched: %s -> %s\n', printed_backend, backend);
        printed_backend = backend;
    end

    pos_counts = zeros(MC, 1);
    neg_counts = zeros(MC, 1);

    if MC < 1
        avg_pos = 0;
        avg_neg = 0;
        return;
    end

    if strcmp(backend, 'legacy')
        if useParallel
            parfor m = 1:MC
                [pos_counts(m), neg_counts(m)] = run_single_mc(A_list, w, seed_state, N, opts.useAsync);
            end
        else
            for m = 1:MC
                [pos_counts(m), neg_counts(m)] = run_single_mc(A_list, w, seed_state, N, opts.useAsync);
            end
        end
        avg_pos = mean(pos_counts);
        avg_neg = mean(neg_counts);
        return;
    end

    A_eff = merge_layer_weights(A_list, w);
    [rp, ci, av] = sparse_to_csr(A_eff);

    if strcmp(backend, 'mex')
        mc_seeds = uint32(randi([1, intmax('int32') - 1], MC, 1));
        useAsyncFlag = double(opts.useAsync);
        % threads 池不能调 MEX：MC 并行放在 OpenMP 内核里。
        % 小图上 OpenMP 调度开销会超过收益，仅在 N 较大时启用。
        nWorkers = 1;
        if useParallel && N >= 180
            nWorkers = feature('numcores');
            p = gcp('nocreate');
            if ~isempty(p)
                nWorkers = max(nWorkers, p.NumWorkers);
            end
        end
        [pos_counts, neg_counts] = cltm_mc_mex( ...
            rp, ci, av, seed_state, useAsyncFlag, mc_seeds, nWorkers);
    else
        if useParallel
            parfor m = 1:MC
                [pos_counts(m), neg_counts(m)] = run_single_mc_csr( ...
                    rp, ci, av, seed_state, N, opts.useAsync);
            end
        else
            for m = 1:MC
                [pos_counts(m), neg_counts(m)] = run_single_mc_csr( ...
                    rp, ci, av, seed_state, N, opts.useAsync);
            end
        end
    end

    avg_pos = mean(pos_counts);
    avg_neg = mean(neg_counts);
end

function backend = resolve_cltm_backend()
    env = lower(strtrim(getenv('DWIM_CLTM_BACKEND')));
    if isempty(env)
        env = lower(strtrim(getenv('MOIM_CLTM_BACKEND')));
    end
    if ismember(env, {'mex', 'csr', 'legacy'})
        if strcmp(env, 'mex') && exist('cltm_mc_mex', 'file') ~= 3
            warning('MOIM:CltmMexMissing', ...
                'MOIM_CLTM_BACKEND=mex 但未找到 cltm_mc_mex。请运行 compile_cltm_mex。回退 csr。');
            backend = 'csr';
            return;
        end
        backend = env;
        return;
    end
    if exist('cltm_mc_mex', 'file') == 3
        backend = 'mex';
    else
        backend = 'csr';
    end
end

function A_eff = merge_layer_weights(A_list, w)
    A_eff = w(1) * A_list{1};
    for l = 2:numel(A_list)
        A_eff = A_eff + w(l) * A_list{l};
    end
end

function [rp, ci, av] = sparse_to_csr(A)
    n = size(A, 1);
    [r, c, v] = find(A);
    if isempty(r)
        rp = zeros(n + 1, 1, 'int32');
        ci = zeros(0, 1, 'int32');
        av = zeros(0, 1);
        return;
    end
    [r, ord] = sort(r);
    c = c(ord);
    v = v(ord);
    rp = zeros(n + 1, 1, 'int32');
    rp(2:end) = int32(accumarray(r, 1, [n, 1]));
    rp = int32(cumsum(double(rp)));
    ci = int32(c - 1);
    av = v;
end

function [pos_count, neg_count] = run_single_mc_csr(rp, ci, av, seed_state, N, useAsync)
    if useAsync
        [pos_count, neg_count] = run_single_mc_async_csr(rp, ci, av, seed_state, N);
    else
        [pos_count, neg_count] = run_single_mc_sync_csr(rp, ci, av, seed_state, N);
    end
end

function v = csr_add_row(v, rp, ci, av, i)
    a = double(rp(i)) + 1;
    b = double(rp(i + 1));
    if a > b
        return;
    end
    cols = double(ci(a:b)) + 1;
    v(cols) = v(cols) + av(a:b);
end

function [input_pos, input_neg] = csr_seed_inputs(rp, ci, av, state, N)
    input_pos = zeros(N, 1);
    input_neg = zeros(N, 1);
    for i = 1:N
        if state(i) == 1
            input_pos = csr_add_row(input_pos, rp, ci, av, i);
        elseif state(i) == -1
            input_neg = csr_add_row(input_neg, rp, ci, av, i);
        end
    end
end

function ns = decide_activation(in_p, in_n, th)
    cross_p = (in_p >= th);
    cross_n = (in_n >= th);
    ns = 0;
    if cross_p && ~cross_n
        ns = 1;
    elseif ~cross_p && cross_n
        ns = -1;
    elseif cross_p && cross_n
        d = in_p - in_n;
        if d > 0
            ns = 1;
        elseif d < 0
            ns = -1;
        else
            ns = 2 * (rand() > 0.5) - 1;
        end
    end
end

function [pos_count, neg_count] = run_single_mc_sync_csr(rp, ci, av, seed_state, N)
    state = seed_state;
    thresholds = rand(N, 1);
    active_mask = (state ~= 0);
    [input_pos, input_neg] = csr_seed_inputs(rp, ci, av, state, N);
    max_pass = N * 5;
    for pass = 1:max_pass
        candidates = find(~active_mask);
        if isempty(candidates)
            break;
        end
        new_pos_idx = false(size(candidates));
        new_neg_idx = false(size(candidates));
        for k = 1:numel(candidates)
            c = candidates(k);
            ns = decide_activation(input_pos(c), input_neg(c), thresholds(c));
            if ns == 1
                new_pos_idx(k) = true;
            elseif ns == -1
                new_neg_idx(k) = true;
            end
        end
        if ~any(new_pos_idx) && ~any(new_neg_idx)
            break;
        end
        real_idx_pos = candidates(new_pos_idx);
        real_idx_neg = candidates(new_neg_idx);
        state(real_idx_pos) = 1;
        state(real_idx_neg) = -1;
        active_mask(real_idx_pos) = true;
        active_mask(real_idx_neg) = true;
        for t = 1:numel(real_idx_pos)
            input_pos = csr_add_row(input_pos, rp, ci, av, real_idx_pos(t));
        end
        for t = 1:numel(real_idx_neg)
            input_neg = csr_add_row(input_neg, rp, ci, av, real_idx_neg(t));
        end
    end
    pos_count = sum(state == 1);
    neg_count = sum(state == -1);
end

function [pos_count, neg_count] = run_single_mc_async_csr(rp, ci, av, seed_state, N)
    state = seed_state;
    thresholds = rand(N, 1);
    active_mask = (state ~= 0);
    [input_pos, input_neg] = csr_seed_inputs(rp, ci, av, state, N);
    max_sweeps = N * 8;
    for sweep = 1:max_sweeps
        candidates = find(~active_mask);
        if isempty(candidates)
            break;
        end
        changed = false;
        perm = candidates(randperm(numel(candidates)));
        for z = 1:numel(perm)
            c = perm(z);
            ns = decide_activation(input_pos(c), input_neg(c), thresholds(c));
            if ns ~= 0
                state(c) = ns;
                active_mask(c) = true;
                changed = true;
                if ns == 1
                    input_pos = csr_add_row(input_pos, rp, ci, av, c);
                else
                    input_neg = csr_add_row(input_neg, rp, ci, av, c);
                end
            end
        end
        if ~changed
            break;
        end
    end
    pos_count = sum(state == 1);
    neg_count = sum(state == -1);
end

function [pos_count, neg_count] = run_single_mc(A_list, w, seed_state, N, useAsync)
    if useAsync
        [pos_count, neg_count] = run_single_mc_async(A_list, w, seed_state, N);
    else
        [pos_count, neg_count] = run_single_mc_sync(A_list, w, seed_state, N);
    end
end

function v = layer_row_contrib(A_list, w, c)
    N = size(A_list{1}, 1);
    v = zeros(N, 1);
    for l = 1:numel(A_list)
        rowl = A_list{l}(c, :);
        if nnz(rowl) > 0
            v = v + w(l) * full(rowl).';
        end
    end
end

function [pos_count, neg_count] = run_single_mc_sync(A_list, w, seed_state, N)
    state = seed_state;
    thresholds = rand(N, 1);
    active_mask = (state ~= 0);
    max_pass = N * 5;
    for pass = 1:max_pass
        vec_pos = (state == 1);
        vec_neg = (state == -1);
        input_pos = combined_influence(A_list, w, vec_pos);
        input_neg = combined_influence(A_list, w, vec_neg);
        candidates = find(~active_mask);
        if isempty(candidates)
            break;
        end
        in_p = input_pos(candidates);
        in_n = input_neg(candidates);
        th = thresholds(candidates);
        cross_p = (in_p >= th);
        cross_n = (in_n >= th);
        new_pos_idx = false(size(candidates));
        new_neg_idx = false(size(candidates));
        mask1 = cross_p & ~cross_n;
        new_pos_idx(mask1) = true;
        mask2 = ~cross_p & cross_n;
        new_neg_idx(mask2) = true;
        mask3 = cross_p & cross_n;
        if any(mask3)
            diff_w = in_p(mask3) - in_n(mask3);
            idx3 = find(mask3);
            sub_mask_p = diff_w > 0;
            sub_mask_n = diff_w < 0;
            sub_mask_eq = diff_w == 0;
            new_pos_idx(idx3(sub_mask_p)) = true;
            new_neg_idx(idx3(sub_mask_n)) = true;
            if any(sub_mask_eq)
                eq_indices = idx3(sub_mask_eq);
                rv = rand(size(eq_indices));
                new_pos_idx(eq_indices(rv > 0.5)) = true;
                new_neg_idx(eq_indices(rv <= 0.5)) = true;
            end
        end
        if ~any(new_pos_idx) && ~any(new_neg_idx)
            break;
        end
        real_idx_pos = candidates(new_pos_idx);
        real_idx_neg = candidates(new_neg_idx);
        state(real_idx_pos) = 1;
        state(real_idx_neg) = -1;
        active_mask(real_idx_pos) = true;
        active_mask(real_idx_neg) = true;
    end
    pos_count = sum(state == 1);
    neg_count = sum(state == -1);
end

function [pos_count, neg_count] = run_single_mc_async(A_list, w, seed_state, N)
    % 异步更新: 每轮对未激活节点随机排列后依次判定；每激活一个节点立即刷新
    % 全局输入场（增量更新），更贴近现实中“随时有人被说服”的过程
    state = seed_state;
    thresholds = rand(N, 1);
    active_mask = (state ~= 0);
    vec_pos = (state == 1);
    vec_neg = (state == -1);
    input_pos = combined_influence(A_list, w, vec_pos);
    input_neg = combined_influence(A_list, w, vec_neg);
    max_sweeps = N * 8;
    for sweep = 1:max_sweeps
        candidates = find(~active_mask);
        if isempty(candidates)
            break;
        end
        changed = false;
        perm = candidates(randperm(numel(candidates)));
        for z = 1:numel(perm)
            c = perm(z);
            in_p = input_pos(c);
            in_n = input_neg(c);
            th = thresholds(c);
            cross_p = (in_p >= th);
            cross_n = (in_n >= th);
            new_s = 0;
            if cross_p && ~cross_n
                new_s = 1;
            elseif ~cross_p && cross_n
                new_s = -1;
            elseif cross_p && cross_n
                d = in_p - in_n;
                if d > 0
                    new_s = 1;
                elseif d < 0
                    new_s = -1;
                else
                    new_s = 2 * (rand() > 0.5) - 1;
                end
            end
            if new_s ~= 0
                state(c) = new_s;
                active_mask(c) = true;
                changed = true;
                dv = layer_row_contrib(A_list, w, c);
                if new_s == 1
                    input_pos = input_pos + dv;
                else
                    input_neg = input_neg + dv;
                end
            end
        end
        if ~changed
            break;
        end
    end
    pos_count = sum(state == 1);
    neg_count = sum(state == -1);
end

function inp = combined_influence(A_list, w, vec)
    inp = zeros(numel(vec), 1);
    for l = 1:numel(A_list)
        inp = inp + w(l) * (A_list{l}' * vec);
    end
end
