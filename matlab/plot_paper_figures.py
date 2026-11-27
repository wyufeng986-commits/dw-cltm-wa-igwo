"""Publication figures for the DWIM paper. Reads CSV + E1 .mat curves. Does not rerun experiments."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
ER = ROOT / "matlab" / "experiment_results"
TABLE = ER / "tables"
OUT = ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {
    "WA-IGWO": "#D55E00",
    "GWO": "#0072B2",
    "PSO": "#009E73",
    "GA": "#CC79A7",
    "Strength": "#E69F00",
    "PageRank": "#000000",
    "Degree": "#56B4E9",
    "Random": "#999999",
    "CELF": "#882255",
    "Trained on W": "#D55E00",
    "Trained on B": "#0072B2",
}
MARKERS = {
    "WA-IGWO": "o",
    "GWO": "s",
    "PSO": "D",
    "GA": "^",
    "Strength": "v",
    "Degree": "P",
}
DS_ORDER = ["FAO-Top4", "Email-EU-T3", "Bitcoin-OTC-T3", "Synthetic-DW"]
DS_FILES = {
    "FAO-Top4": "FAO_Top4",
    "Email-EU-T3": "Email_EU_T3",
    "Bitcoin-OTC-T3": "Bitcoin_OTC_T3",
    "Synthetic-DW": "Synthetic_DW",
}
PANEL = {
    "FAO-Top4": "FAO-Top4",
    "Email-EU-T3": "Email-EU",
    "Bitcoin-OTC-T3": "Bitcoin-OTC",
    "Synthetic-DW": "Synthetic-DW",
}

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def save(fig, stem: str):
    p = OUT / stem
    fig.savefig(p.with_suffix(".pdf"))
    fig.savefig(p.with_suffix(".png"))
    plt.close(fig)
    print("wrote", p.with_suffix(".pdf"))


def read_csv(name: str) -> list[dict]:
    with (TABLE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def panel_tag(ax, letter: str):
    ax.text(
        -0.12,
        1.08,
        f"({letter})",
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


# ---------------------------------------------------------------------------
# Fig. 1  DW-CLTM concept
# ---------------------------------------------------------------------------
def fig01_concept():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))

    # (a) directed weighted multiplex, two layers
    ax = axes[0]
    pos = {
        0: (0.22, 0.62),
        1: (0.72, 0.78),
        2: (0.78, 0.28),
        3: (0.28, 0.22),
        4: (0.50, 0.50),
    }
    edges = [
        (0, 1, 0.35, 0.22),
        (0, 4, 0.90, 0.18),
        (4, 2, 0.55, 0.20),
        (1, 2, 0.25, 0.16),
        (3, 4, 0.70, 0.18),
        (3, 2, 0.20, 0.14),
    ]
    for yoff, alpha, col in ((0.08, 0.55, "#94A3B8"), (-0.08, 0.90, "#334155")):
        for u, v, w, _ in edges:
            x0, y0 = pos[u][0], pos[u][1] + yoff
            x1, y1 = pos[v][0], pos[v][1] + yoff
            ax.annotate(
                "",
                xy=(x1, y1),
                xytext=(x0, y0),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=col,
                    lw=0.6 + 3.2 * w,
                    mutation_scale=9,
                    alpha=alpha,
                    shrinkA=8,
                    shrinkB=8,
                ),
            )
    for i, (x, y) in pos.items():
        ax.scatter([x], [y], s=90, c="white", edgecolors="#1E293B", linewidths=0.9, zorder=5)
        ax.text(x, y, str(i + 1), ha="center", va="center", fontsize=8, zorder=6)
    ax.text(0.08, 0.90, "layer 1", fontsize=7, color="#64748B")
    ax.text(0.08, 0.10, "layer 2", fontsize=7, color="#334155")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.05, 0.95)
    ax.axis("off")
    ax.set_title("(a) Directed weighted layers", loc="left", fontsize=10)

    # (b) incoming strength vs unit votes
    ax = axes[1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Circle((0.5, 0.42), 0.11, facecolor="#F8FAFC", edgecolor="#1E293B", lw=1.0, zorder=3))
    ax.text(0.5, 0.42, r"$v$", ha="center", va="center", fontsize=11, zorder=4)
    preds = [((0.18, 0.78), 0.95, COLORS["WA-IGWO"]), ((0.50, 0.88), 0.22, "#94A3B8"), ((0.82, 0.78), 0.18, "#94A3B8")]
    for (x, y), w, c in preds:
        ax.annotate(
            "",
            xy=(0.50, 0.52),
            xytext=(x, y),
            arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7 + 4.0 * w, mutation_scale=10, shrinkA=6, shrinkB=10),
        )
        ax.scatter([x], [y], s=55, c="white", edgecolors=c, linewidths=1.1, zorder=5)
        ax.text(x, y + 0.08, f"{w:.2f}", ha="center", fontsize=8, color=c)
    ax.plot([0.18, 0.82], [0.18, 0.18], color="#CBD5E1", lw=6, solid_capstyle="round")
    ax.plot([0.18, 0.62], [0.18, 0.18], color=COLORS["WA-IGWO"], lw=6, solid_capstyle="round")
    ax.axvline(0.58, ymin=0.10, ymax=0.28, color="#1E293B", lw=1.0, ls="--")
    ax.text(0.58, 0.07, r"$\theta_v$", ha="center", fontsize=9)
    ax.text(0.40, 0.26, r"$I_P$", color=COLORS["WA-IGWO"], fontsize=9)
    ax.set_title("(b) Incoming strength, not votes", loc="left", fontsize=10)

    # (c) competitive rule
    ax = axes[2]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    nodes = [
        (0.22, 0.72, COLORS["WA-IGWO"], "+"),
        (0.50, 0.78, "#7A1C2A", r"$-$"),
        (0.78, 0.70, "white", "0"),
        (0.30, 0.32, COLORS["WA-IGWO"], "+"),
        (0.62, 0.28, "#7A1C2A", r"$-$"),
        (0.82, 0.38, "white", "0"),
    ]
    for x, y, fc, lab in nodes:
        ax.scatter([x], [y], s=140, c=fc, edgecolors="#1E293B", linewidths=0.8, zorder=4)
        tc = "white" if fc in (COLORS["WA-IGWO"], "#7A1C2A") else "#1E293B"
        ax.text(x, y, lab, ha="center", va="center", color=tc, fontsize=9, zorder=5)
    ax.annotate("", xy=(0.30, 0.40), xytext=(0.22, 0.64), arrowprops=dict(arrowstyle="-|>", color=COLORS["WA-IGWO"], lw=1.4))
    ax.annotate("", xy=(0.62, 0.36), xytext=(0.50, 0.70), arrowprops=dict(arrowstyle="-|>", color="#7A1C2A", lw=1.4))
    ax.text(0.50, 0.08, "winner-takes-most", ha="center", fontsize=8, color="#475569")
    ax.set_title("(c) Competitive activation", loc="left", fontsize=10)

    fig.tight_layout(w_pad=1.2)
    save(fig, "fig01_dwcltm_concept")


# ---------------------------------------------------------------------------
# Fig. 2  WA-IGWO block diagram
# ---------------------------------------------------------------------------
def fig02_algorithm():
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.55)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F8FAFC"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor=fc,
                edgecolor="#334155",
                lw=0.9,
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.2)

    def arr(x0, y0, x1, y1, rad=0.0):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#334155",
                lw=1.0,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )

    # top row: scores -> I1 -> evaluate -> I2/I3
    box(0.20, 2.55, 2.15, 1.05, "WIP, Align, $G$\nfrom weighted $\\mathbf{A}$", "#EEF2FF")
    box(2.65, 2.55, 2.15, 1.05, "I1 mixed init\nWIP / Align / PR", "#FFF4E5")
    box(5.10, 2.55, 2.15, 1.05, "Evaluate $\\sigma^+$\nDW-CLTM / MEX", "#F8FAFC")
    box(7.55, 2.55, 2.20, 1.05, "I2 $a(t)$, I3 mix\nGWO enclose", "#E8F6EF")
    # bottom row: decode -> I4 -> I5 -> accept
    box(0.20, 0.35, 2.15, 1.05, "Decode $k$-set\nmask $S_N$", "#F8FAFC")
    box(2.65, 0.35, 2.15, 1.05, "I4 align mutation", "#FFF4E5")
    box(5.10, 0.35, 2.15, 1.05, "I5 WIP local swap", "#FFF4E5")
    box(7.55, 0.35, 2.20, 1.05, "Accept if $\\sigma^+$ rises\n(noisy late keep)", "#F8FAFC")

    arr(2.35, 3.07, 2.65, 3.07)
    arr(4.80, 3.07, 5.10, 3.07)
    arr(7.25, 3.07, 7.55, 3.07)
    arr(8.65, 2.55, 1.28, 1.40, rad=0.18)
    arr(2.35, 0.87, 2.65, 0.87)
    arr(4.80, 0.87, 5.10, 0.87)
    arr(7.25, 0.87, 7.55, 0.87)
    arr(8.65, 1.40, 6.18, 2.55, rad=0.12)
    ax.text(5.0, 4.28, "WA-IGWO  (weight-aware operators in amber)", ha="center", fontsize=10)
    save(fig, "fig02_waigwo_flow")


# ---------------------------------------------------------------------------
# Fig. 3  E1 bars
# ---------------------------------------------------------------------------
def fig03_e1_bars():
    rows = read_csv("E1_main_sigma_pos.csv")
    by = {(r["dataset"], r["algo"]): r for r in rows}
    algos = ["WA-IGWO", "GWO", "PSO", "GA", "Strength", "PageRank", "Degree", "Random"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    letters = "abcd"
    x = np.arange(len(algos))
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, letters):
        means = [float(by[(ds, a)]["mean"]) for a in algos]
        stds = [float(by[(ds, a)]["std"]) for a in algos]
        cols = [COLORS[a] for a in algos]
        ax.bar(x, means, yerr=stds, color=cols, edgecolor="none", width=0.78, capsize=2, error_kw={"lw": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
    fig.tight_layout()
    save(fig, "fig03_e1_bars")


# ---------------------------------------------------------------------------
# Fig. 4  search curves
# ---------------------------------------------------------------------------
def _load_curves(ds_file: str, algo: str):
    folder = ER / "main" / ds_file / algo
    curves = []
    for p in sorted(folder.glob("run_*.mat")):
        m = loadmat(str(p), squeeze_me=True, struct_as_record=False)
        c = np.asarray(m["curve"], dtype=float).ravel()
        if c.size >= 2:
            curves.append(c)
    if not curves:
        return None, None, None
    L = min(len(c) for c in curves)
    M = np.vstack([c[:L] for c in curves])
    return np.arange(L), M.mean(0), M.std(0, ddof=1)


def fig04_curves():
    swarms = ["WA-IGWO", "GWO", "PSO", "GA"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    letters = "abcd"
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, letters):
        for algo in swarms:
            t, mu, sd = _load_curves(DS_FILES[ds], algo)
            if t is None:
                continue
            ax.plot(t, mu, color=COLORS[algo], marker=MARKERS[algo], ms=3, markevery=max(len(t) // 8, 1), lw=1.4, label=algo)
            ax.fill_between(t, mu - sd, mu + sd, color=COLORS[algo], alpha=0.12, lw=0)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best search $\\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
        if ds == "FAO-Top4":
            ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig04_e1_curves")


# ---------------------------------------------------------------------------
# Fig. 5  budget
# ---------------------------------------------------------------------------
def fig05_budget():
    rows = read_csv("E2_budget_sigma_pos.csv")
    algos = ["WA-IGWO", "GWO", "Strength", "Degree"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    letters = "abcd"
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, letters):
        for algo in algos:
            sub = [r for r in rows if r["dataset"] == ds and r["algo"] == algo]
            sub = sorted(sub, key=lambda r: float(r["seed_frac"]))
            x = [100 * float(r["seed_frac"]) for r in sub]
            y = [float(r["mean"]) for r in sub]
            e = [float(r["std"]) for r in sub]
            ax.errorbar(
                x, y, yerr=e, color=COLORS[algo], marker=MARKERS[algo], ms=5, lw=1.4, capsize=2, label=algo
            )
        ax.set_xlabel(r"$k_P/N$ (\%)")
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
        if ds == "FAO-Top4":
            ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig05_e2_budget")


# ---------------------------------------------------------------------------
# Fig. 6  weight ablation, eval on weighted world
# ---------------------------------------------------------------------------
def fig06_weight():
    rows = read_csv("E3_weight_ablation.csv")
    methods = ["WA-IGWO", "Strength", "Degree"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    letters = "ab"
    for ax, ds, let in zip(axes, ["FAO-Top4", "Synthetic-DW"], letters):
        x = np.arange(len(methods))
        w = [float(next(r["eval_weighted_mean"] for r in rows if r["dataset"] == ds and r["train_world"] == "weighted" and r["algo"] == a)) for a in methods]
        b = [float(next(r["eval_weighted_mean"] for r in rows if r["dataset"] == ds and r["train_world"] == "binary" and r["algo"] == a)) for a in methods]
        we = [float(next(r["eval_weighted_std"] for r in rows if r["dataset"] == ds and r["train_world"] == "weighted" and r["algo"] == a)) for a in methods]
        be = [float(next(r["eval_weighted_std"] for r in rows if r["dataset"] == ds and r["train_world"] == "binary" and r["algo"] == a)) for a in methods]
        ax.bar(x - 0.18, w, 0.36, yerr=we, color=COLORS["WA-IGWO"], capsize=2, label="Train weighted", error_kw={"lw": 0.7})
        ax.bar(x + 0.18, b, 0.36, yerr=be, color=COLORS["GWO"], capsize=2, label="Train binary", error_kw={"lw": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylabel(r"$\sigma^+$ on weighted DW-CLTM")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
        if ds == "FAO-Top4":
            ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    save(fig, "fig06_e3_weight")


# ---------------------------------------------------------------------------
# Fig. 7  layer mixing
# ---------------------------------------------------------------------------
def fig07_layer():
    rows = read_csv("E4_layer_weight.csv")
    mix_order = ["strength", "uniform", "edges"]
    mix_lab = {"strength": "strength", "uniform": "uniform", "edges": r"$\propto\sqrt{|E|}$"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    for ax, ds, let in zip(axes, ["FAO-Top4", "Synthetic-DW"], "ab"):
        x = np.arange(len(mix_order))
        for j, algo in enumerate(["WA-IGWO", "Strength"]):
            y = [float(next(r["mean"] for r in rows if r["dataset"] == ds and r["mixing"] == m and r["algo"] == algo)) for m in mix_order]
            e = [float(next(r["std"] for r in rows if r["dataset"] == ds and r["mixing"] == m and r["algo"] == algo)) for m in mix_order]
            ax.bar(x + (j - 0.5) * 0.36, y, 0.34, yerr=e, color=COLORS[algo], capsize=2, label=algo, error_kw={"lw": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels([mix_lab[m] for m in mix_order])
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
        if ds == "FAO-Top4":
            ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig07_e4_layer")


# ---------------------------------------------------------------------------
# Fig. 8  antagonist
# ---------------------------------------------------------------------------
def fig08_antagonist():
    rows = read_csv("E6_antagonist.csv")
    algos = ["WA-IGWO", "Strength", "Degree"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    letters = "abcd"
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, letters):
        for algo in algos:
            sub = [r for r in rows if r["dataset"] == ds and r["algo"] == algo]
            sub = sorted(sub, key=lambda r: float(r["neg_frac"]))
            x = [100 * float(r["neg_frac"]) for r in sub]
            y = [float(r["mean"]) for r in sub]
            e = [float(r["std"]) for r in sub]
            ax.errorbar(x, y, yerr=e, color=COLORS[algo], marker=MARKERS[algo], ms=5, lw=1.4, capsize=2, label=algo)
        ax.set_xlabel(r"$k_N/N$ (\%)")
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
        if ds == "FAO-Top4":
            ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig08_e6_antagonist")


# ---------------------------------------------------------------------------
# Fig. 9  operator ablation
# ---------------------------------------------------------------------------
def fig09_operators():
    rows = read_csv("E5_algorithm_ablation.csv")
    order = ["Full", "noI1", "noI2", "noI3", "noI4", "noI5"]
    labs = ["Full", "no I1", "no I2", "no I3", "no I4", "no I5"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15))
    for ax, ds, let in zip(axes, ["FAO-Top4", "Synthetic-DW"], "ab"):
        y = [float(next(r["mean"] for r in rows if r["dataset"] == ds and r["variant"] == v)) for v in order]
        e = [float(next(r["std"] for r in rows if r["dataset"] == ds and r["variant"] == v)) for v in order]
        cols = [COLORS["WA-IGWO"] if v == "Full" else "#94A3B8" for v in order]
        ax.bar(np.arange(len(order)), y, yerr=e, color=cols, capsize=2, error_kw={"lw": 0.7})
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(labs, rotation=25, ha="right")
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
    fig.tight_layout()
    save(fig, "fig09_e5_operators")


# ---------------------------------------------------------------------------
# Fig. 10  E1 seed Jaccard (WA / Strength / Degree)
# ---------------------------------------------------------------------------
def fig10_overlap():
    rows = read_csv("E1_seed_jaccard.csv")
    trio = ["WA-IGWO", "Strength", "Degree"]
    short = ["WA", "Str", "Deg"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    cmap = plt.cm.YlOrBr
    im = None
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, "abcd"):
        M = np.zeros((3, 3))
        for i, a in enumerate(trio):
            for j, b in enumerate(trio):
                rec = next(r for r in rows if r["dataset"] == ds and r["algo_a"] == a and r["algo_b"] == b)
                M[i, j] = float(rec["mean"])
        im = ax.imshow(M, vmin=0.0, vmax=1.0, cmap=cmap)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(short)
        ax.set_yticklabels(short)
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color="#1E293B")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
    fig.tight_layout()
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.04, label="Jaccard")
    save(fig, "fig10_e1_overlap")


# ---------------------------------------------------------------------------
# Fig. 11  CELF vs WA / Strength / Degree
# ---------------------------------------------------------------------------
def fig11_celf():
    rows = read_csv("E1_celf_sigma_pos.csv")
    algos = ["WA-IGWO", "CELF", "Strength", "Degree"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    x = np.arange(len(algos))
    for ax, ds, let in zip(axes.ravel(), DS_ORDER, "abcd"):
        recs = [next(r for r in rows if r["dataset"] == ds and r["algo"] == a) for a in algos]
        means = [float(r["mean"]) for r in recs]
        stds = [float(r["std"]) for r in recs]
        cols = [COLORS[a] for a in algos]
        ax.bar(x, means, yerr=stds, color=cols, edgecolor="none", width=0.72, capsize=2, error_kw={"lw": 0.7})
        ax.set_xticks(x)
        ax.set_xticklabels(algos, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(r"$\sigma^+$")
        ax.set_title(PANEL[ds], loc="left")
        panel_tag(ax, let)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, ls=":", lw=0.5, color="#CBD5E1")
    fig.tight_layout()
    save(fig, "fig11_celf")


def main():
    fig01_concept()
    fig02_algorithm()
    fig03_e1_bars()
    fig04_curves()
    fig05_budget()
    fig06_weight()
    fig07_layer()
    fig08_antagonist()
    fig09_operators()
    fig10_overlap()
    fig11_celf()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
