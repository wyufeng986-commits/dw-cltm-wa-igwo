# MATLAB experiment code

Main implementation for DW-CLTM + WA-IGWO.

## One-time setup

```matlab
cd matlab
setup_path
compile_cltm_mex
test_dw_cltm_mex
build_experiment_datasets   % needs ../data/raw/ unless .mat packs already exist
run_smoke
```

## Reproduce main comparisons

```matlab
run_main('main', 'all')
run_main('weight_ablation', 'all')
run_main('budget', 'FAO_Top4')
run_paper_experiments       % longer protocol batch
```

Summaries already shipped under `experiment_results_v3/summary_*.txt`.
To re-aggregate local CSV/MAT outputs:

```powershell
python summarize_results.py
```
