"""Build processed directed-weighted multiplex .npz files."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.centrality import weight_gini
from src.utils.io_multiplex import multiplex_stats, save_multiplex

DATA = Path(__file__).resolve().parent
RAW = DATA / "raw"
PROC = DATA / "processed"
PROC.mkdir(parents=True, exist_ok=True)


def column_normalize(A: sparse.csr_matrix) -> sparse.csr_matrix:
    """Scale column v if incoming strength > 1 (classic LT bound)."""
    A = A.tocsc(copy=True).astype(np.float64)
    col_sum = np.asarray(A.sum(axis=0)).ravel()
    scale = np.ones(A.shape[1], dtype=np.float64)
    over = col_sum > 1.0
    scale[over] = 1.0 / col_sum[over]
    A = A @ sparse.diags(scale)
    A = A.tocsr()
    A.eliminate_zeros()
    return A


def drop_self_loops(A: sparse.csr_matrix) -> sparse.csr_matrix:
    A = A.tolil(copy=True)
    A.setdiag(0)
    A = A.tocsr()
    A.eliminate_zeros()
    return A


def log1p_data(A: sparse.csr_matrix) -> sparse.csr_matrix:
    B = A.tocsr(copy=True)
    if B.nnz:
        B.data = np.log1p(np.clip(B.data, 0, None))
    return B


def from_triples(n: int, triples: list[tuple[int, int, float]]) -> sparse.csr_matrix:
    if not triples:
        return sparse.csr_matrix((n, n), dtype=np.float64)
    rows, cols, data = zip(*triples)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n), dtype=np.float64)
    A.sum_duplicates()
    return drop_self_loops(A)


def remap_ids(ids) -> dict[int, int]:
    uniq = sorted(set(int(x) for x in ids))
    return {old: i for i, old in enumerate(uniq)}


def layer_weights_from_strength(layers) -> np.ndarray:
    s = np.array([float(np.sqrt(max(A.data.sum(), 0.0))) if A.nnz else 0.0 for A in layers])
    if s.sum() <= 0:
        return np.ones(len(layers)) / len(layers)
    return s / s.sum()


def finalize(layers, log_compress: bool) -> list[sparse.csr_matrix]:
    out = []
    for A in layers:
        A = drop_self_loops(A.tocsr())
        if log_compress:
            A = log1p_data(A)
        out.append(column_normalize(A))
    return out


def find_edges_file(folder: Path) -> Path | None:
    if not folder.exists():
        return None
    cands = (
        list(folder.glob("*edges*"))
        + list(folder.glob("*.edges"))
        + list(folder.glob("*.csv"))
        + list(folder.glob("*.txt"))
        + list(folder.glob("*.gml"))
    )
    for p in cands:
        if p.is_file() and "readme" not in p.name.lower() and "node" not in p.name.lower():
            return p
    return None


def _parse_weighted_edge(line: str, csv_order: str) -> tuple[int, int, int, float] | None:
    raw = line.strip()
    if not raw or raw.startswith("%") or raw.startswith("#"):
        return None
    parts = [p.strip() for p in raw.split(",")] if "," in raw else raw.split()
    if len(parts) < 3:
        return None
    try:
        nums = [float(x) for x in parts[:4]]
    except ValueError:
        return None
    if csv_order == "src_tgt_w_layer":
        u, v, w = int(nums[0]), int(nums[1]), nums[2]
        layer = int(nums[3]) if len(nums) > 3 else 1
    else:
        # MuxViz / De Domenico: layer u v weight
        if len(nums) < 4:
            return None
        layer, u, v, w = int(nums[0]), int(nums[1]), int(nums[2]), nums[3]
    if w <= 0 or u == v:
        return None
    return layer, u, v, w


def _fao_layer_name(folder: Path, layer_id: int) -> str:
    gprops = folder / "gprops.csv"
    if not gprops.exists():
        return f"commodity_{layer_id}"
    text = gprops.read_text(encoding="utf-8", errors="ignore")
    key = f"{layer_id}: '"
    pos = text.find(key)
    if pos < 0:
        key = f"{layer_id}: \""
        pos = text.find(key)
    if pos < 0:
        return f"commodity_{layer_id}"
    start = pos + len(key)
    end = text.find("'", start)
    if end < 0:
        end = text.find('"', start)
    if end < 0:
        return f"commodity_{layer_id}"
    return text[start:end].replace("_", " ")


def _detect_edge_order(path: Path) -> str:
    head = path.read_text(encoding="utf-8", errors="ignore").splitlines()[:5]
    text = " ".join(head).lower()
    if "source" in text and "layer" in text:
        return "src_tgt_w_layer"
    return "layer_u_v_w"


def build_fao(top_l: int = 4) -> dict | None:
    folder = RAW / "fao_trade"
    path = folder / "edges.csv"
    if not path.exists():
        path = find_edges_file(folder)
    if path is None:
        print("FAO: raw edges not found")
        return None
    order = _detect_edge_order(path)
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            rec = _parse_weighted_edge(line, order)
            if rec is not None:
                rows.append(rec)
    if not rows:
        print("FAO: empty parse")
        return None
    strength = defaultdict(float)
    for layer, u, v, w in rows:
        strength[layer] += w
    top_layers = [ly for ly, _ in sorted(strength.items(), key=lambda kv: -kv[1])[:top_l]]
    nodes = set()
    for layer, u, v, w in rows:
        if layer in top_layers:
            nodes.add(u)
            nodes.add(v)
    mp = remap_ids(nodes)
    n = len(mp)
    buckets = {ly: defaultdict(float) for ly in top_layers}
    for layer, u, v, w in rows:
        if layer in top_layers:
            buckets[layer][(mp[u], mp[v])] += w
    layers = []
    for ly in top_layers:
        triples = [(i, j, w) for (i, j), w in buckets[ly].items()]
        layers.append(from_triples(n, triples))
    layers = finalize(layers, log_compress=True)
    names = [_fao_layer_name(folder, ly) for ly in top_layers]
    meta = {
        "source": "De Domenico FAO Multiplex Trade / Netzschleuder fao_trade",
        "raw_layers_kept": top_layers,
        "weight": "log1p(trade USD) + column LT normalize",
        "edge_order": order,
    }
    out = PROC / "FAO_Top4.npz"
    save_multiplex(out, layers, name="FAO_Top4", layer_names=names, layer_weights=layer_weights_from_strength(layers), meta=meta)
    return {"name": "FAO_Top4", "path": str(out), **multiplex_stats(layers), "gini": weight_gini(layers)}


def build_email() -> dict | None:
    path = RAW / "email_eu_temporal" / "email-Eu-core-temporal.txt"
    if not path.exists():
        print("Email-EU: raw file not found")
        return None
    events = []
    nodes = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            u, v, t = int(parts[0]), int(parts[1]), int(parts[2])
            if u == v:
                continue
            events.append((t, u, v))
            nodes.add(u)
            nodes.add(v)
    events.sort()
    mp = remap_ids(nodes)
    n = len(mp)
    cuts = np.quantile([e[0] for e in events], [1 / 3, 2 / 3])
    buckets = [defaultdict(float) for _ in range(3)]
    for t, u, v in events:
        if t <= cuts[0]:
            b = 0
        elif t <= cuts[1]:
            b = 1
        else:
            b = 2
        buckets[b][(mp[u], mp[v])] += 1.0
    layers = [from_triples(n, [(i, j, w) for (i, j), w in b.items()]) for b in buckets]
    layers = finalize(layers, log_compress=True)
    names = ["early", "mid", "late"]
    meta = {
        "source": "SNAP email-Eu-core-temporal",
        "weight": "log1p(email count) + column LT normalize",
        "time_cuts": [float(cuts[0]), float(cuts[1])],
    }
    out = PROC / "Email_EU_T3.npz"
    save_multiplex(out, layers, name="Email_EU_T3", layer_names=names, layer_weights=layer_weights_from_strength(layers), meta=meta)
    return {"name": "Email_EU_T3", "path": str(out), **multiplex_stats(layers), "gini": weight_gini(layers)}


def build_bitcoin(max_nodes: int = 700) -> dict | None:
    path = RAW / "bitcoin_otc" / "soc-sign-bitcoinotc.csv"
    if not path.exists():
        print("Bitcoin-OTC: raw file not found")
        return None
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 4:
                continue
            u, v, w, t = int(float(parts[0])), int(float(parts[1])), float(parts[2]), float(parts[3])
            if w <= 0 or u == v:
                continue
            rows.append((t, u, v, w))
    if not rows:
        print("Bitcoin-OTC: no positive ratings")
        return None
    strength = defaultdict(float)
    for _, u, v, w in rows:
        strength[u] += w
        strength[v] += 0.25 * w
    keep = {nid for nid, _ in sorted(strength.items(), key=lambda kv: -kv[1])[:max_nodes]}
    rows = [r for r in rows if r[1] in keep and r[2] in keep]
    mp = remap_ids(keep)
    n = len(mp)
    rows.sort()
    cuts = np.quantile([r[0] for r in rows], [1 / 3, 2 / 3])
    buckets = [defaultdict(list) for _ in range(3)]
    for t, u, v, w in rows:
        if t <= cuts[0]:
            b = 0
        elif t <= cuts[1]:
            b = 1
        else:
            b = 2
        buckets[b][(mp[u], mp[v])].append(w)
    layers = []
    for b in buckets:
        triples = [(i, j, float(np.mean(ws))) for (i, j), ws in b.items()]
        layers.append(from_triples(n, triples))
    layers = finalize(layers, log_compress=False)
    names = ["early", "mid", "late"]
    meta = {
        "source": "SNAP soc-sign-bitcoin-otc",
        "weight": "mean positive rating (1-10) + column LT normalize",
        "max_nodes": max_nodes,
        "time_cuts": [float(cuts[0]), float(cuts[1])],
    }
    out = PROC / "Bitcoin_OTC_T3.npz"
    save_multiplex(out, layers, name="Bitcoin_OTC_T3", layer_names=names, layer_weights=layer_weights_from_strength(layers), meta=meta)
    return {"name": "Bitcoin_OTC_T3", "path": str(out), **multiplex_stats(layers), "gini": weight_gini(layers)}


def directed_ws(n: int, k: int, p: float, rng: np.random.Generator) -> sparse.csr_matrix:
    rows, cols = [], []
    for i in range(n):
        for d in range(1, k + 1):
            j = (i + d) % n
            if rng.random() < p:
                j = int(rng.integers(0, n))
            if i != j:
                rows.append(i)
                cols.append(j)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    return drop_self_loops(A)


def directed_ba(n: int, m: int, rng: np.random.Generator) -> sparse.csr_matrix:
    assert n > m >= 1
    rows, cols = [], []
    targets = list(range(m))
    for i in range(m):
        for j in range(i + 1, m):
            rows += [i, j]
            cols += [j, i]
    stub = targets.copy()
    for new in range(m, n):
        chosen = set()
        while len(chosen) < m:
            chosen.add(int(stub[int(rng.integers(0, len(stub)))]))
        for t in chosen:
            rows.append(new)
            cols.append(t)
            stub.append(new)
            stub.append(t)
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A.sum_duplicates()
    return drop_self_loops(A)


def directed_er(n: int, p: float, rng: np.random.Generator) -> sparse.csr_matrix:
    mask = rng.random((n, n)) < p
    np.fill_diagonal(mask, False)
    return drop_self_loops(sparse.csr_matrix(mask.astype(np.float64)))


def assign_lognormal_weights(A: sparse.csr_matrix, rng: np.random.Generator, sigma: float = 1.2) -> sparse.csr_matrix:
    B = A.tocsr(copy=True)
    if B.nnz:
        B.data = rng.lognormal(mean=0.0, sigma=sigma, size=B.nnz)
    return B


def build_synthetic(n: int = 200, seed: int = 20260906) -> dict:
    rng = np.random.default_rng(seed)
    raw_layers = [
        directed_ws(n, k=3, p=0.12, rng=rng),
        directed_ba(n, m=2, rng=rng),
        directed_er(n, p=0.035, rng=rng),
    ]
    weighted = [assign_lognormal_weights(A, rng) for A in raw_layers]
    layers = finalize(weighted, log_compress=True)
    names = ["WS", "BA", "ER"]
    meta = {
        "source": "synthetic directed-weighted multiplex",
        "weight": "LogNormal then log1p + column LT normalize",
        "seed": seed,
    }
    out = PROC / "Synthetic_DW.npz"
    save_multiplex(out, layers, name="Synthetic_DW", layer_names=names, layer_weights=layer_weights_from_strength(layers), meta=meta)
    binary = finalize([drop_self_loops(A) for A in raw_layers], log_compress=False)
    save_multiplex(
        PROC / "Synthetic_DW_binary.npz",
        binary,
        name="Synthetic_DW_binary",
        layer_names=names,
        layer_weights=layer_weights_from_strength(binary),
        meta={"source": "binarized copy of Synthetic_DW", "seed": seed},
    )
    return {"name": "Synthetic_DW", "path": str(out), **multiplex_stats(layers), "gini": weight_gini(layers)}


def binarize_existing(src_name: str, dst_name: str) -> dict | None:
    src = PROC / f"{src_name}.npz"
    if not src.exists():
        return None
    from src.utils.io_multiplex import load_multiplex

    pack = load_multiplex(src)
    binary = []
    for A in pack["layers"]:
        B = A.tocsr(copy=True)
        if B.nnz:
            B.data[:] = 1.0
        binary.append(column_normalize(drop_self_loops(B)))
    out = PROC / f"{dst_name}.npz"
    save_multiplex(
        out,
        binary,
        name=dst_name,
        layer_names=pack["layer_names"],
        layer_weights=layer_weights_from_strength(binary),
        meta={"binarized_from": src_name},
    )
    return {"name": dst_name, "path": str(out), **multiplex_stats(binary), "gini": weight_gini(binary)}


def main() -> None:
    manifest = []
    for fn in (build_synthetic, build_fao, build_email, build_bitcoin):
        print(f"-- {fn.__name__}")
        rec = fn()
        if rec:
            manifest.append(rec)
            print(f"   {rec['name']}: N={rec['n_nodes']} L={rec['n_layers']} E={rec['edges_total']} gini={rec['gini']:.3f}")
    bin_rec = binarize_existing("FAO_Top4", "FAO_Top4_binary")
    if bin_rec:
        manifest.append(bin_rec)
    (PROC / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nWrote", PROC / "manifest.json")


if __name__ == "__main__":
    main()
