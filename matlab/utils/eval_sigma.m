function [sig_pos, sig_neg] = eval_sigma(A_list, w, S_pos, S_neg, n_mc, useParallel, useAsync)
    if nargin < 6, useParallel = true; end
    if nargin < 7, useAsync = false; end
    opts = struct('useAsync', useAsync, 'layerWeights', w);
    [sig_pos, sig_neg] = DW_CLTM_propagation(A_list, S_pos, S_neg, n_mc, useParallel, opts);
end
