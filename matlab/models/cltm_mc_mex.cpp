/*
 * cltm_mc_mex.cpp  —  Competitive Linear Threshold Model, one or many MC trials.
 *
 * Thread-safe: no mutable globals. Safe under parpool('threads') and parpool('local').
 * Inner trial is sequential (async CLTM is order-dependent). MATLAB parfor supplies
 * parallelism across trials; do not enable OpenMP here (would oversubscribe).
 *
 * MATLAB:
 *   [pos, neg] = cltm_mc_mex(rp, ci, av, seed_state, useAsync, rng_seeds)
 *
 *   rp          int32 (N+1)×1   0-based CSR row pointer of A_eff = sum_l w_l A_l
 *   ci          int32 nnz×1     0-based column indices
 *   av          double nnz×1    edge weights (layer weights already baked in)
 *   seed_state  double N×1      +1 / -1 / 0
 *   useAsync    scalar          nonzero → async random-order updates
 *   rng_seeds   uint32/double M×1   mt19937 seeds, one per trial
 *   nThreads    optional scalar     OpenMP thread count (omit or <=0 → default)
 *
 *   pos, neg    double M×1      activated-node counts per trial
 *
 * Semantics match matlab/models/CLTM_propagation.m (CSR / incremental form).
 */

#include "mex.h"

#include <algorithm>
#include <cstdint>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct CsrGraph {
    const std::int32_t* rp;
    const std::int32_t* ci;
    const double* av;
    int n;
};

struct TrialBuffers {
    std::vector<std::int8_t> state;
    std::vector<std::uint8_t> active;
    std::vector<double> th;
    std::vector<double> in_p;
    std::vector<double> in_n;
    std::vector<int> cand;
    std::vector<int> new_pos;
    std::vector<int> new_neg;

    void ensure(int n)
    {
        const auto un = static_cast<std::size_t>(n);
        state.resize(un);
        active.resize(un);
        th.resize(un);
        in_p.resize(un);
        in_n.resize(un);
        cand.resize(un);
        new_pos.resize(un);
        new_neg.resize(un);
    }
};

inline void add_row(double* inout, const CsrGraph& g, int node)
{
    const std::int32_t a = g.rp[node];
    const std::int32_t b = g.rp[node + 1];
    for (std::int32_t e = a; e < b; ++e) {
        inout[g.ci[e]] += g.av[e];
    }
}

inline int decide_state(double in_p, double in_n, double th,
                        std::mt19937& rng,
                        std::uniform_real_distribution<double>& U)
{
    const bool cross_p = (in_p >= th);
    const bool cross_n = (in_n >= th);
    if (cross_p && !cross_n) {
        return 1;
    }
    if (!cross_p && cross_n) {
        return -1;
    }
    if (cross_p && cross_n) {
        const double d = in_p - in_n;
        if (d > 0.0) {
            return 1;
        }
        if (d < 0.0) {
            return -1;
        }
        return (U(rng) > 0.5) ? 1 : -1;
    }
    return 0;
}

void seed_inputs(const CsrGraph& g, TrialBuffers& b)
{
    std::fill(b.in_p.begin(), b.in_p.end(), 0.0);
    std::fill(b.in_n.begin(), b.in_n.end(), 0.0);
    for (int i = 0; i < g.n; ++i) {
        if (b.state[static_cast<std::size_t>(i)] == 1) {
            add_row(b.in_p.data(), g, i);
        } else if (b.state[static_cast<std::size_t>(i)] == -1) {
            add_row(b.in_n.data(), g, i);
        }
    }
}

void init_trial(const CsrGraph& g, const double* seed_state, TrialBuffers& b,
                std::mt19937& rng, std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    for (int i = 0; i < n; ++i) {
        const double s = seed_state[i];
        std::int8_t st = 0;
        if (s > 0.5) {
            st = 1;
        } else if (s < -0.5) {
            st = -1;
        }
        b.state[static_cast<std::size_t>(i)] = st;
        b.active[static_cast<std::size_t>(i)] = (st != 0) ? 1 : 0;
        b.th[static_cast<std::size_t>(i)] = U(rng);
    }
    seed_inputs(g, b);
}

void run_async(const CsrGraph& g, TrialBuffers& b, std::mt19937& rng,
               std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    const int max_sweeps = n * 8;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        int n_cand = 0;
        for (int i = 0; i < n; ++i) {
            if (b.active[static_cast<std::size_t>(i)] == 0) {
                b.cand[static_cast<std::size_t>(n_cand++)] = i;
            }
        }
        if (n_cand == 0) {
            break;
        }
        for (int i = n_cand - 1; i > 0; --i) {
            std::uniform_int_distribution<int> dist(0, i);
            const int j = dist(rng);
            std::swap(b.cand[static_cast<std::size_t>(i)],
                      b.cand[static_cast<std::size_t>(j)]);
        }
        bool changed = false;
        for (int z = 0; z < n_cand; ++z) {
            const int c = b.cand[static_cast<std::size_t>(z)];
            const auto uc = static_cast<std::size_t>(c);
            const int ns = decide_state(b.in_p[uc], b.in_n[uc], b.th[uc], rng, U);
            if (ns == 0) {
                continue;
            }
            b.state[uc] = static_cast<std::int8_t>(ns);
            b.active[uc] = 1;
            changed = true;
            if (ns == 1) {
                add_row(b.in_p.data(), g, c);
            } else {
                add_row(b.in_n.data(), g, c);
            }
        }
        if (!changed) {
            break;
        }
    }
}

void run_sync(const CsrGraph& g, TrialBuffers& b, std::mt19937& rng,
              std::uniform_real_distribution<double>& U)
{
    const int n = g.n;
    const int max_pass = n * 5;
    for (int pass = 0; pass < max_pass; ++pass) {
        int n_pos = 0;
        int n_neg = 0;
        for (int c = 0; c < n; ++c) {
            if (b.active[static_cast<std::size_t>(c)] != 0) {
                continue;
            }
            const auto uc = static_cast<std::size_t>(c);
            const int ns = decide_state(b.in_p[uc], b.in_n[uc], b.th[uc], rng, U);
            if (ns == 1) {
                b.new_pos[static_cast<std::size_t>(n_pos++)] = c;
            } else if (ns == -1) {
                b.new_neg[static_cast<std::size_t>(n_neg++)] = c;
            }
        }
        if (n_pos == 0 && n_neg == 0) {
            break;
        }
        for (int k = 0; k < n_pos; ++k) {
            const int c = b.new_pos[static_cast<std::size_t>(k)];
            b.state[static_cast<std::size_t>(c)] = 1;
            b.active[static_cast<std::size_t>(c)] = 1;
            add_row(b.in_p.data(), g, c);
        }
        for (int k = 0; k < n_neg; ++k) {
            const int c = b.new_neg[static_cast<std::size_t>(k)];
            b.state[static_cast<std::size_t>(c)] = -1;
            b.active[static_cast<std::size_t>(c)] = 1;
            add_row(b.in_n.data(), g, c);
        }
    }
}

void count_states(const TrialBuffers& b, int n, double* pos, double* neg)
{
    int p = 0;
    int q = 0;
    for (int i = 0; i < n; ++i) {
        const std::int8_t st = b.state[static_cast<std::size_t>(i)];
        if (st == 1) {
            ++p;
        } else if (st == -1) {
            ++q;
        }
    }
    *pos = static_cast<double>(p);
    *neg = static_cast<double>(q);
}

void run_trial(const CsrGraph& g, const double* seed_state, bool use_async,
               std::uint32_t seed, TrialBuffers& buf, double* pos, double* neg)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    init_trial(g, seed_state, buf, rng, U);
    if (use_async) {
        run_async(g, buf, rng, U);
    } else {
        run_sync(g, buf, rng, U);
    }
    count_states(buf, g.n, pos, neg);
}

const std::int32_t* as_int32(const mxArray* a)
{
    if (mxGetClassID(a) != mxINT32_CLASS) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Type", "rp/ci must be int32.");
    }
    return static_cast<const std::int32_t*>(mxGetData(a));
}

const double* as_double(const mxArray* a)
{
    if (!mxIsDouble(a) || mxIsComplex(a)) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Type", "Expected real double array.");
    }
    return mxGetPr(a);
}

std::vector<std::uint32_t> read_seeds(const mxArray* a)
{
    const mwSize n = mxGetNumberOfElements(a);
    std::vector<std::uint32_t> seeds(static_cast<std::size_t>(n));
    if (mxGetClassID(a) == mxUINT32_CLASS) {
        const auto* p = static_cast<const std::uint32_t*>(mxGetData(a));
        std::copy(p, p + n, seeds.begin());
        return seeds;
    }
    if (mxIsDouble(a) && !mxIsComplex(a)) {
        const double* p = mxGetPr(a);
        for (mwSize i = 0; i < n; ++i) {
            double v = p[i];
            if (!(v >= 0.0) || v > 4294967295.0) {
                mexErrMsgIdAndTxt("MOIM:CltmMex:Seed", "rng_seeds must be in [0, 2^32-1].");
            }
            seeds[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(v);
        }
        return seeds;
    }
    mexErrMsgIdAndTxt("MOIM:CltmMex:Type", "rng_seeds must be uint32 or double.");
    return seeds;
}

}  // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    if (nrhs != 6 && nrhs != 7) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Nargin",
                          "Usage: [pos,neg] = cltm_mc_mex(rp,ci,av,seed_state,useAsync,rng_seeds[,nThreads])");
    }
    if (nlhs > 2) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Nargout", "At most two outputs.");
    }

    const std::int32_t* rp = as_int32(prhs[0]);
    const std::int32_t* ci = as_int32(prhs[1]);
    const double* av = as_double(prhs[2]);
    const double* seed_state = as_double(prhs[3]);

    const mwSize rp_n = mxGetNumberOfElements(prhs[0]);
    if (rp_n < 2) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Size", "rp must have length N+1, N>=1.");
    }
    const int n = static_cast<int>(rp_n - 1);
    if (n <= 0 || static_cast<mwSize>(n) != mxGetNumberOfElements(prhs[3])) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Size", "seed_state length must equal numel(rp)-1.");
    }

    const mwSize nnz = mxGetNumberOfElements(prhs[1]);
    if (mxGetNumberOfElements(prhs[2]) != nnz) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Size", "ci and av must have the same length.");
    }
    if (rp[0] != 0 || rp[n] != static_cast<std::int32_t>(nnz)) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:CSR",
                          "Invalid CSR: rp(1) must be 0 and rp(end) must equal numel(ci).");
    }
    for (mwSize e = 0; e < nnz; ++e) {
        const std::int32_t j = ci[e];
        if (j < 0 || j >= n) {
            mexErrMsgIdAndTxt("MOIM:CltmMex:CSR", "Column index out of range.");
        }
    }

    const bool use_async = (mxGetScalar(prhs[4]) != 0.0);
    const std::vector<std::uint32_t> seeds = read_seeds(prhs[5]);
    const mwSize n_mc = static_cast<mwSize>(seeds.size());
    if (n_mc < 1) {
        mexErrMsgIdAndTxt("MOIM:CltmMex:Seed", "rng_seeds must be non-empty.");
    }

    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
    if (nrhs >= 7 && mxGetScalar(prhs[6]) > 0.0) {
        nthreads = static_cast<int>(mxGetScalar(prhs[6]));
        omp_set_num_threads(nthreads);
    }
#endif

    plhs[0] = mxCreateDoubleMatrix(n_mc, 1, mxREAL);
    mxArray* neg_arr = mxCreateDoubleMatrix(n_mc, 1, mxREAL);
    double* pos = mxGetPr(plhs[0]);
    double* neg = mxGetPr(neg_arr);

    const CsrGraph g{rp, ci, av, n};

#if defined(_OPENMP)
    if (nthreads > 1) {
#pragma omp parallel
        {
            TrialBuffers buf;
            buf.ensure(n);
#pragma omp for schedule(static)
            for (mwSize m = 0; m < n_mc; ++m) {
                run_trial(g, seed_state, use_async, seeds[static_cast<std::size_t>(m)],
                          buf, pos + m, neg + m);
            }
        }
    } else
#endif
    {
        TrialBuffers buf;
        buf.ensure(n);
        for (mwSize m = 0; m < n_mc; ++m) {
            run_trial(g, seed_state, use_async, seeds[static_cast<std::size_t>(m)],
                      buf, pos + m, neg + m);
        }
    }

    if (nlhs >= 2) {
        plhs[1] = neg_arr;
    } else {
        mxDestroyArray(neg_arr);
    }
}
