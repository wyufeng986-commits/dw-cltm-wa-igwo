# Edge-Weight-Guided Grey Wolf Optimization for Competitive Influence Maximization on Directed Weighted Multilayer Networks

MATLAB code accompanying the paper *A Method for Competitive Influence Maximization on Directed Weighted Multilayer Networks* (中文稿《一种面向有向加权多层网络的竞争影响力最大化方法》).

This repository contains **only** the model, algorithms, experiment runners, and summary tables used for that paper. Prototypes and unrelated project files are not included.

## Contents

| Path | Role |
|------|------|
| `matlab/models/` | DW-CLTM propagation (`DW_CLTM_propagation.m`) and OpenMP Monte Carlo MEX (`cltm_mc_mex.cpp`) |
| `matlab/algorithms/` | WA-IGWO and baselines (standard GWO, PSO, GA, heuristics, CELF) |
| `matlab/utils/` | Layer weights, centrality scores, seed decoding, evaluation helpers |
| `matlab/dataset/` | Network builders and preprocessed `.mat` packs used in the paper |
| `matlab/run_*.m` | Experiment entry points (main comparison, weight ablation, budget, async, …) |
| `matlab/experiment_results_v3/` | Text summaries matching the reported tables |
| `data/` | Scripts to download / assemble raw public edge lists |

## Requirements

- MATLAB (R2020b or later recommended)
- C++ compiler supported by `mex` (for the OpenMP Monte Carlo kernel)
- Optional: Python 3 for `data/download_datasets.py` and result summarization scripts

## Quick start

```matlab
cd matlab
setup_path
compile_cltm_mex    % builds cltm_mc_mex; falls back to CSR/parfor if unavailable
test_dw_cltm_mex
run_smoke
run_main('main', 'Synthetic_DW')
```

Rebuild networks from raw sources (after downloading with Python):

```powershell
python data/download_datasets.py
```

```matlab
build_experiment_datasets
```

Paper-scale batch (long-running):

```matlab
run_paper_experiments
```

Default protocol: population 50, 150 iterations, 1000 MC trials during search, 10000 for final evaluation, 30 repeats. See `experiment_config.m`.

## Networks

- FAO-Top4 (trade)
- Email-EU-T3 (temporal email)
- Bitcoin-OTC-T3 (positive trust ratings)
- Synthetic-DW (directed WS / BA / ER layers with lognormal weights)

## Citation

If you use this code, please cite the corresponding paper once it is published.
