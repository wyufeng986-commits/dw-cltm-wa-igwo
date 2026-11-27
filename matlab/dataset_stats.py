"""Print N, L, E, Gini from official MATLAB .mat multiplexes."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.sparse import csc_matrix


def gini_from_layers(layers):
    vals = []
    for A in layers:
        if hasattr(A, "data"):
            vals.append(np.asarray(A.data).ravel())
        else:
            a = np.asarray(A)
            vals.append(a[a > 0].ravel())
    x = np.concatenate(vals) if vals else np.array([])
    x = x[x > 0]
    if x.size == 0:
        return float("nan")
    x = np.sort(x)
    n = x.size
    return float((2 * np.sum(np.arange(1, n + 1) * x) / (n * np.sum(x))) - (n + 1) / n)


def main():
    dsdir = Path(__file__).resolve().parent / "dataset"
    for p in sorted(dsdir.glob("*.mat")):
        m = loadmat(str(p), squeeze_me=True, struct_as_record=False)
        layers = m["layers"]
        if not isinstance(layers, np.ndarray):
            layers = np.array([layers])
        layers = list(np.atleast_1d(layers))
        n = int(np.asarray(m["n_nodes"]).reshape(-1)[0])
        L = int(np.asarray(m["n_layers"]).reshape(-1)[0])
        e = 0
        for A in layers:
            e += int(csc_matrix(A).nnz) if not hasattr(A, "nnz") else int(A.nnz)
        print(f"{p.stem:24s} N={n:4d} L={L} E={e:6d} G={gini_from_layers(layers):.3f}")


if __name__ == "__main__":
    main()
