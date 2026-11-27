"""Summarize MATLAB DWIM experiment .mat files into CSV + JSON.

Does not invent numbers. Missing suites stay empty.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse, stats
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
ER = ROOT / "experiment_results"
OUT = ER / "tables"
OUT.mkdir(parents=True, exist_ok=True)

ALGO_ORDER = ["WA-IGWO", "GWO", "PSO", "GA", "Strength", "PageRank", "Degree", "Random"]
DS_ORDER = ["FAO_Top4", "Email_EU_T3", "Bitcoin_OTC_T3", "Synthetic_DW"]
DS_LABEL = {
    "FAO_Top4": "FAO-Top4",
    "Email_EU_T3": "Email-EU-T3",
    "Bitcoin_OTC_T3": "Bitcoin-OTC-T3",
    "Synthetic_DW": "Synthetic-DW",
}


def _cell(x):
    if isinstance(x, np.ndarray):
        if x.dtype == object:
            return _cell(x.reshape(-1)[0])
        if x.size == 1:
            return x.reshape(-1)[0]
        return x
    return x


def _str(x) -> str:
    x = _cell(x)
    if isinstance(x, bytes):
        return x.decode("utf-8", "ignore")
    if isinstance(x, np.ndarray) and x.dtype.kind in {"U", "S"}:
        return str(x.reshape(-1)[0])
    return str(x)


def _float(x) -> float:
    return float(np.asarray(_cell(x)).reshape(-1)[0])


def _int(x) -> int:
    return int(np.asarray(_cell(x)).reshape(-1)[0])


def load_run(path: Path) -> dict:
    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    rec = {k: m[k] for k in m if not k.startswith("__")}
    out = {"path": str(path)}
    for k, v in rec.items():
        if k in {"seeds", "curve"}:
            out[k] = np.asarray(_cell(v)).ravel().tolist()
        elif k in {
            "sigma_pos",
            "sigma_neg",
            "search_fitness",
            "eval_weighted",
            "eval_binary",
            "seed_frac",
            "neg_frac",
            "sigma_pos_sync",
            "sigma_neg_sync",
            "sigma_pos_async",
            "sigma_neg_async",
        }:
            out[k] = _float(v)
        elif k in {"run", "k_p", "k_n", "n_eval"}:
            out[k] = _int(v)
        elif k in {"elapsed_search_sec", "elapsed_final_sec", "elapsed_sec"}:
            out[k] = _float(v)
        else:
            try:
                out[k] = _str(v)
            except Exception:
                out[k] = v
    return out


def collect(pattern: str) -> list[dict]:
    rows = []
    for p in sorted(ER.glob(pattern)):
        if p.name == "summary.mat":
            continue
        try:
            rows.append(load_run(p))
        except Exception as e:
            rows.append({"path": str(p), "error": str(e)})
    return rows


def mean_std(xs):
    a = np.asarray(xs, dtype=float)
    if a.size == 0:
        return math.nan, math.nan, 0
    return float(a.mean()), float(a.std(ddof=1) if a.size > 1 else 0.0), int(a.size)


def write_csv(path: Path, header: list[str], rows: list[list]):
    path.write_text(
        ",".join(header) + "\n" + "\n".join(",".join(str(c) for c in r) for r in rows) + "\n",
        encoding="utf-8",
    )


def summarize_main():
    rows = collect("main/*/*/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        by[(r.get("dataset"), r.get("algo"))].append(r["sigma_pos"])
    table = []
    raw = []
    for ds in DS_ORDER:
        strength = by.get((ds, "Strength"), [])
        s_mean = float(np.mean(strength)) if strength else math.nan
        for algo in ALGO_ORDER:
            xs = by.get((ds, algo), [])
            mu, sd, n = mean_std(xs)
            lift = 100.0 * (mu - s_mean) / s_mean if s_mean and not math.isnan(mu) else math.nan
            table.append([DS_LABEL.get(ds, ds), algo, n, f"{mu:.4f}", f"{sd:.4f}", f"{lift:.2f}"])
            raw.append({"dataset": ds, "algo": algo, "n": n, "mean": mu, "std": sd, "lift_vs_strength_pct": lift, "values": xs})
    write_csv(OUT / "E1_main_sigma_pos.csv", ["dataset", "algo", "n", "mean", "std", "lift_vs_strength_pct"], table)
    # Wilcoxon vs WA-IGWO
    wrows = []
    for ds in DS_ORDER:
        wa = by.get((ds, "WA-IGWO"), [])
        for algo in ALGO_ORDER:
            if algo == "WA-IGWO":
                continue
            xs = by.get((ds, algo), [])
            if len(wa) >= 3 and len(xs) >= 3:
                stat, p = stats.ranksums(wa, xs, alternative="greater")
            else:
                stat, p = math.nan, math.nan
            wrows.append([DS_LABEL.get(ds, ds), algo, f"{stat:.4f}" if not math.isnan(stat) else "", f"{p:.4g}" if not math.isnan(p) else "", len(wa), len(xs)])
    write_csv(OUT / "E1_wilcoxon_WA_greater.csv", ["dataset", "baseline", "ranksum", "p_one_sided_greater", "n_wa", "n_base"], wrows)
    return raw, wrows


def summarize_budget():
    rows = collect("budget/**/run_*.mat")
    # path: budget/DS/frac_0.05/Algo/run_k.mat
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        frac = r.get("seed_frac")
        if frac is None:
            # infer from path
            parts = Path(r["path"]).parts
            tag = [p for p in parts if p.startswith("frac_")]
            frac = float(tag[0].split("_")[1]) if tag else math.nan
        by[(r.get("dataset"), float(frac), r.get("algo"))].append(r["sigma_pos"])
    table = []
    raw = []
    fracs = [0.02, 0.03, 0.05, 0.08, 0.10]
    algos = ["WA-IGWO", "GWO", "Strength", "Degree"]
    for ds in DS_ORDER:
        for f in fracs:
            for algo in algos:
                xs = by.get((ds, f, algo), [])
                mu, sd, n = mean_std(xs)
                table.append([DS_LABEL.get(ds, ds), f"{f:.2f}", algo, n, f"{mu:.4f}", f"{sd:.4f}"])
                raw.append({"dataset": ds, "frac": f, "algo": algo, "n": n, "mean": mu, "std": sd})
    write_csv(OUT / "E2_budget_sigma_pos.csv", ["dataset", "seed_frac", "algo", "n", "mean", "std"], table)
    return raw


def summarize_weight():
    rows = collect("weight_ablation/*/*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r:
            continue
        key = (r.get("dataset"), r.get("train_world"), r.get("algo"))
        by[key].append(r)
    table = []
    raw = []
    for ds in ["FAO_Top4", "Synthetic_DW"]:
        for world in ["weighted", "binary"]:
            for algo in ["WA-IGWO", "Strength", "Degree"]:
                recs = by.get((ds, world, algo), [])
                ew = [x["eval_weighted"] for x in recs if "eval_weighted" in x]
                eb = [x["eval_binary"] for x in recs if "eval_binary" in x]
                mw, sw, nw = mean_std(ew)
                mb, sb, nb = mean_std(eb)
                table.append([DS_LABEL.get(ds, ds), world, algo, nw, f"{mw:.4f}", f"{sw:.4f}", f"{mb:.4f}", f"{sb:.4f}"])
                raw.append({"dataset": ds, "train_world": world, "algo": algo, "n": nw, "mean_eval_W": mw, "std_W": sw, "mean_eval_B": mb, "std_B": sb})
    write_csv(
        OUT / "E3_weight_ablation.csv",
        ["dataset", "train_world", "algo", "n", "eval_weighted_mean", "eval_weighted_std", "eval_binary_mean", "eval_binary_std"],
        table,
    )
    return raw


def summarize_ablation():
    rows = collect("algorithm_ablation/*/*/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        by[(r.get("dataset"), r.get("variant"))].append(r["sigma_pos"])
    table = []
    raw = []
    variants = ["Full", "noI1", "noI2", "noI3", "noI4", "noI5"]
    for ds in ["FAO_Top4", "Synthetic_DW"]:
        full = by.get((ds, "Full"), [])
        fmu = float(np.mean(full)) if full else math.nan
        for v in variants:
            xs = by.get((ds, v), [])
            mu, sd, n = mean_std(xs)
            drop = 100.0 * (fmu - mu) / fmu if fmu and not math.isnan(mu) else math.nan
            table.append([DS_LABEL.get(ds, ds), v, n, f"{mu:.4f}", f"{sd:.4f}", f"{drop:.2f}"])
            raw.append({"dataset": ds, "variant": v, "n": n, "mean": mu, "std": sd, "drop_vs_full_pct": drop})
    write_csv(OUT / "E5_algorithm_ablation.csv", ["dataset", "variant", "n", "mean", "std", "drop_vs_full_pct"], table)
    return raw


def summarize_layer_weight():
    rows = collect("layer_weight/**/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        mix = r.get("mixing")
        if not mix:
            parts = Path(r["path"]).parts
            for cand in ("strength", "uniform", "edges"):
                if cand in parts:
                    mix = cand
                    break
        by[(r.get("dataset"), mix, r.get("algo"))].append(r["sigma_pos"])
    table = []
    raw = []
    for ds in ["FAO_Top4", "Synthetic_DW"]:
        for mix in ["strength", "uniform", "edges"]:
            for algo in ["WA-IGWO", "Strength"]:
                xs = by.get((ds, mix, algo), [])
                mu, sd, n = mean_std(xs)
                table.append([DS_LABEL.get(ds, ds), mix, algo, n, f"{mu:.4f}", f"{sd:.4f}"])
                raw.append({"dataset": ds, "mixing": mix, "algo": algo, "n": n, "mean": mu, "std": sd, "values": xs})
    write_csv(OUT / "E4_layer_weight.csv", ["dataset", "mixing", "algo", "n", "mean", "std"], table)
    return raw


def summarize_antagonist():
    rows = collect("antagonist/**/run_*.mat")
    by = defaultdict(list)
    kns_seen = set()
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        kn = r.get("neg_frac")
        if kn is None:
            parts = Path(r["path"]).parts
            tag = [p for p in parts if p.startswith("kn_")]
            kn = float(tag[0].split("_")[1]) if tag else math.nan
        kn = float(kn)
        kns_seen.add(kn)
        by[(r.get("dataset"), kn, r.get("algo"))].append(r["sigma_pos"])
    table = []
    raw = []
    kns = sorted(kns_seen) if kns_seen else [0.03, 0.05, 0.08]
    for ds in DS_ORDER:
        for kn in kns:
            for algo in ["WA-IGWO", "Strength", "Degree"]:
                xs = by.get((ds, kn, algo), [])
                mu, sd, n = mean_std(xs)
                table.append([DS_LABEL.get(ds, ds), f"{kn:.2f}", algo, n, f"{mu:.4f}", f"{sd:.4f}"])
                raw.append({"dataset": ds, "neg_frac": kn, "algo": algo, "n": n, "mean": mu, "std": sd, "values": xs})
    write_csv(OUT / "E6_antagonist.csv", ["dataset", "neg_frac", "algo", "n", "mean", "std"], table)
    return raw


def _jaccard(a, b) -> float:
    A = {int(x) for x in np.asarray(a).ravel()}
    B = {int(x) for x in np.asarray(b).ravel()}
    u = A | B
    if not u:
        return 1.0
    return len(A & B) / len(u)


def _raw_out_strength(ds_file: str) -> np.ndarray:
    d = loadmat(str(ROOT / "dataset" / f"{ds_file}.mat"), squeeze_me=True, struct_as_record=False)
    layers = d["layers"]
    if not isinstance(layers, np.ndarray):
        layers = np.array([layers], dtype=object)
    N = int(np.asarray(_cell(d["n_nodes"])).reshape(-1)[0])
    s = np.zeros(N, dtype=float)
    for A in layers.ravel():
        if sparse.issparse(A):
            s += np.asarray(A.sum(axis=1)).ravel()
        else:
            s += np.asarray(A, dtype=float).sum(axis=1).ravel()
    return s


def summarize_e1_sigma_neg():
    rows = collect("main/*/*/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_neg" not in r:
            continue
        by[(r.get("dataset"), r.get("algo"))].append(r["sigma_neg"])
    table = []
    for ds in DS_ORDER:
        for algo in ALGO_ORDER:
            xs = by.get((ds, algo), [])
            mu, sd, n = mean_std(xs)
            table.append([DS_LABEL.get(ds, ds), algo, n, f"{mu:.4f}", f"{sd:.4f}"])
    write_csv(OUT / "E1_main_sigma_neg.csv", ["dataset", "algo", "n", "mean", "std"], table)
    return table


def summarize_e1_seed_strength():
    strength = {ds: _raw_out_strength(ds) for ds in DS_ORDER}
    rows = collect("main/*/*/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "seeds" not in r:
            continue
        ds = r.get("dataset")
        s = strength.get(ds)
        if s is None:
            continue
        idx = np.asarray(r["seeds"], dtype=int) - 1
        if idx.size == 0 or np.any(idx < 0) or np.any(idx >= s.size):
            continue
        by[(ds, r.get("algo"))].append(float(s[idx].sum()))
    table = []
    for ds in DS_ORDER:
        for algo in ALGO_ORDER:
            xs = by.get((ds, algo), [])
            mu, sd, n = mean_std(xs)
            table.append([DS_LABEL.get(ds, ds), algo, n, f"{mu:.4f}", f"{sd:.4f}"])
    write_csv(OUT / "E1_seed_out_strength.csv", ["dataset", "algo", "n", "mean_sum_raw_out_strength", "std"], table)
    return table


def summarize_e1_overlap():
    trio = ["WA-IGWO", "Strength", "Degree"]
    rows = collect("main/*/*/run_*.mat")
    seeds = defaultdict(list)
    for r in rows:
        if "error" in r or "seeds" not in r:
            continue
        if r.get("algo") not in trio:
            continue
        seeds[(r.get("dataset"), r.get("algo"))].append(np.asarray(r["seeds"], dtype=int).ravel())
    pair_rows = []
    mat_rows = []
    self_rows = []
    for ds in DS_ORDER:
        sets = {}
        n_run = 0
        for algo in trio:
            lst = seeds.get((ds, algo), [])
            sets[algo] = lst
            n_run = max(n_run, len(lst))
        M = np.zeros((3, 3))
        S = np.zeros((3, 3))
        for i, ai in enumerate(trio):
            for j, aj in enumerate(trio):
                vals = []
                n = min(len(sets.get(ai, [])), len(sets.get(aj, [])))
                for r in range(n):
                    vals.append(_jaccard(sets[ai][r], sets[aj][r]))
                mu, sd, _ = mean_std(vals)
                M[i, j] = mu
                S[i, j] = sd
                pair_rows.append([DS_LABEL.get(ds, ds), ai, aj, n, f"{mu:.4f}", f"{sd:.4f}"])
        for i, algo in enumerate(trio):
            mat_rows.append(
                [DS_LABEL.get(ds, ds), algo] + [f"{M[i, j]:.4f}" for j in range(3)] + [f"{S[i, j]:.4f}" for j in range(3)]
            )
        wa = sets.get("WA-IGWO", [])
        pair_js = []
        for a in range(len(wa)):
            for b in range(a + 1, len(wa)):
                pair_js.append(_jaccard(wa[a], wa[b]))
        mu, sd, n = mean_std(pair_js)
        self_rows.append([DS_LABEL.get(ds, ds), "WA-IGWO", n, f"{mu:.4f}", f"{sd:.4f}"])
    write_csv(
        OUT / "E1_seed_jaccard.csv",
        ["dataset", "algo_a", "algo_b", "n", "mean", "std"],
        pair_rows,
    )
    write_csv(
        OUT / "E1_seed_jaccard_matrix.csv",
        ["dataset", "row"] + [f"mean_{a}" for a in trio] + [f"std_{a}" for a in trio],
        mat_rows,
    )
    write_csv(OUT / "E1_wa_self_jaccard.csv", ["dataset", "algo", "n_pairs", "mean", "std"], self_rows)
    return pair_rows, self_rows


def summarize_async():
    rows = collect("async_eval/*/*/run_*.mat")
    by = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos_async" not in r:
            continue
        by[(r.get("dataset"), r.get("algo"))].append(r)
    table = []
    for ds in DS_ORDER:
        for algo in ALGO_ORDER:
            recs = by.get((ds, algo), [])
            sy = [x["sigma_pos_sync"] for x in recs if "sigma_pos_sync" in x]
            asy = [x["sigma_pos_async"] for x in recs]
            mu_s, sd_s, ns = mean_std(sy)
            mu_a, sd_a, na = mean_std(asy)
            drop = 100.0 * (mu_a - mu_s) / mu_s if mu_s and not math.isnan(mu_a) else math.nan
            table.append(
                [
                    DS_LABEL.get(ds, ds),
                    algo,
                    na,
                    f"{mu_s:.4f}" if ns else "",
                    f"{sd_s:.4f}" if ns else "",
                    f"{mu_a:.4f}" if na else "",
                    f"{sd_a:.4f}" if na else "",
                    f"{drop:.2f}" if not math.isnan(drop) else "",
                ]
            )
    write_csv(
        OUT / "E1_async_sigma_pos.csv",
        ["dataset", "algo", "n", "sync_mean", "sync_std", "async_mean", "async_std", "async_vs_sync_pct"],
        table,
    )
    return table


def summarize_greedy():
    rows = collect("greedy/**/run_*.mat")
    by = defaultdict(list)
    ne = defaultdict(list)
    tm = defaultdict(list)
    for r in rows:
        if "error" in r or "sigma_pos" not in r:
            continue
        key = (r.get("dataset"), r.get("algo"))
        by[key].append(r["sigma_pos"])
        if "n_eval" in r:
            ne[key].append(r["n_eval"])
        if "elapsed_search_sec" in r:
            tm[key].append(r["elapsed_search_sec"])
    e1 = collect("main/*/*/run_*.mat")
    e1_by = defaultdict(list)
    e1_ne = defaultdict(list)
    for r in e1:
        if "error" in r or "sigma_pos" not in r:
            continue
        if r.get("algo") not in {"WA-IGWO", "Strength", "Degree", "GA"}:
            continue
        key = (r.get("dataset"), r.get("algo"))
        e1_by[key].append(r["sigma_pos"])
        if "n_eval" in r:
            e1_ne[key].append(r["n_eval"])
    table = []
    for ds in DS_ORDER:
        for algo in ["CELF", "WA-IGWO", "Strength", "GA", "Degree"]:
            if algo == "CELF":
                xs = by.get((ds, "CELF"), [])
                nxs = ne.get((ds, "CELF"), [])
                txs = tm.get((ds, "CELF"), [])
            else:
                xs = e1_by.get((ds, algo), [])
                nxs = e1_ne.get((ds, algo), [])
                txs = []
            mu, sd, n = mean_std(xs)
            nmu, nsd, _ = mean_std(nxs)
            tmu, tsd, _ = mean_std(txs)
            table.append(
                [
                    DS_LABEL.get(ds, ds),
                    algo,
                    n,
                    f"{mu:.4f}" if n else "",
                    f"{sd:.4f}" if n else "",
                    f"{nmu:.1f}" if nxs else "",
                    f"{tmu:.2f}" if txs else "",
                ]
            )
    write_csv(
        OUT / "E1_celf_sigma_pos.csv",
        ["dataset", "algo", "n", "mean", "std", "n_eval_mean", "search_sec_mean"],
        table,
    )
    return table


def count_files():
    counts = {}
    for suite in [
        "main",
        "budget",
        "weight_ablation",
        "algorithm_ablation",
        "layer_weight",
        "antagonist",
        "smoke",
        "async_eval",
        "greedy",
    ]:
        d = ER / suite
        if not d.is_dir():
            counts[suite] = 0
            continue
        counts[suite] = len(list(d.rglob("*.mat")))
    return counts


def main():
    payload = {
        "file_counts": count_files(),
        "E1": None,
        "E2": None,
        "E3": None,
        "E4": None,
        "E5": None,
        "E6": None,
    }
    e1, w = summarize_main()
    payload["E1"] = e1
    payload["E1_wilcoxon"] = [
        {"dataset": a, "baseline": b, "ranksum": c, "p": d, "n_wa": e, "n_base": f} for a, b, c, d, e, f in w
    ]
    payload["E2"] = summarize_budget()
    payload["E3"] = summarize_weight()
    payload["E4"] = summarize_layer_weight()
    payload["E5"] = summarize_ablation()
    payload["E6"] = summarize_antagonist()
    payload["E1_sigma_neg"] = summarize_e1_sigma_neg()
    payload["E1_seed_strength"] = summarize_e1_seed_strength()
    payload["E1_overlap"], payload["E1_wa_self_jaccard"] = summarize_e1_overlap()
    payload["E1_async"] = summarize_async()
    payload["E1_celf"] = summarize_greedy()
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Wrote", OUT)
    print("file_counts", payload["file_counts"])


if __name__ == "__main__":
    main()
