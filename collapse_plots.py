"""Collapse diagnostics and report figures for a set of embedding files.

Usage:
  python collapse_plots.py --out figures --tag e100 \
      "Slow SVReg=path/a.npz" "Greedy=path/b.npz" "Anti-cluster=path/c.npz"

Each method keeps the same colour and marker in every figure: the names in
METHOD_ORDER get fixed styles, any other name gets the next free one.

For each model this computes, with the same functions as analyze_embeddings.py:
  - scale: mean standard deviation per dimension of the raw validation embeddings;
  - effective rank (raw and standardized) and the standardized PCs for 90% / 99%
    of the variance, on the training embeddings;
  - linear and kNN validation MSE for alpha and zeta using only the top-n PCs.

Writes, under --out:
  collapse_<tag>.csv      one row per model
  curves_<tag>.npz        per-PC probe curves and eigenvalues, for re-plotting
  spectra_<tag>.pdf/.png  normalized eigenvalue spectrum of the standardized embeddings
  pcs_<tag>.pdf/.png      zeta validation MSE (linear, kNN) against the number of PCs

As in score.py, hyperparameters are chosen on val and reported on val. The test split
is loaded only for the id checks and is never scored.
"""

import argparse
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

from analyze_embeddings import probes, spectrum
from score import SPLITS, load, standardize

DIMS = (1, 2, 4, 8, 16, 32, 64, 128)
# Okabe-Ito colours (colour-blind safe), plus a marker and line style per model so the
# lines stay distinguishable in greyscale.
COLOURS = ("#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#999999")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
STYLES = ("-", "--", "-.", ":", "-", "--", "-.", ":")
METHOD_ORDER = ("Slow SVReg", "Slow SVReg K=8192", "Greedy", "Anti-cluster",
                "VICReg", "SIGReg λ=4", "SVReg", "No regularizer")


def diagnose(X, y):
    """Collapse statistics and per-PC probe curves for one embedding file."""
    stats = {"scale": float(X["val"].std(axis=0).mean())}
    _, raw = spectrum(X["train"])
    Xs, ys = standardize(X), standardize(y)
    eig_std, std = spectrum(Xs["train"])
    stats.update(rank_raw=raw["eff_rank"], rank_std=std["eff_rank"], n90=std["n90"], n99=std["n99"])

    pca = PCA().fit(Xs["train"])
    Z = {s: pca.transform(Xs[s]) for s in SPLITS}
    d = Z["train"].shape[1]
    rows = []
    for n in sorted({n for n in DIMS if n < d} | {d}):
        (_, lin), (_, knn) = probes({s: Z[s][:, :n] for s in SPLITS}, ys)
        rows.append((n, lin[0], lin[1], knn[0], knn[1]))
    curve = np.array(rows)  # columns: n, linear alpha, linear zeta, kNN alpha, kNN zeta
    stats.update(linear=float(curve[-1, 1:3].mean()), knn=float(curve[-1, 3:5].mean()))
    return stats, eig_std, curve


def style_index(name, results):
    """Fixed style for the names in METHOD_ORDER; other names take the next free styles."""
    if name in METHOD_ORDER:
        return METHOD_ORDER.index(name)
    others = [n for n in results if n not in METHOD_ORDER]
    return len(METHOD_ORDER) + others.index(name)


def style(k):
    return dict(color=COLOURS[k % len(COLOURS)], marker=MARKERS[k % len(MARKERS)],
                linestyle=STYLES[k % len(STYLES)], linewidth=2, markersize=5)


def plot_spectra(results, path, top=32):
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for name, (_, eig, _) in results.items():
        p = eig / eig.sum()
        n = min(top, len(p))
        ax.plot(np.arange(1, n + 1), p[:n], label=name, markevery=4, **style(style_index(name, results)))
    ax.set_yscale("log")
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Fraction of variance")
    ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
    fig.tight_layout()  # no legend: same styles as the pcs figure, which has one
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def plot_pcs(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.4), sharey=True)
    for name, (_, _, curve) in results.items():
        axes[0].plot(curve[:, 0], curve[:, 2], label=name, **style(style_index(name, results)))
        axes[1].plot(curve[:, 0], curve[:, 4], label=name, **style(style_index(name, results)))
    for ax, title in zip(axes, ("Linear", "kNN")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMS, [str(n) for n in DIMS])
        ax.set_xlabel("Number of principal components")
        ax.set_title(title, fontsize=9)
        ax.grid(True, color="#dddddd", linewidth=0.6)
    axes[0].set_ylabel(r"$\zeta$ validation MSE")
    axes[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help='"Name=path.npz", in a fixed order')
    ap.add_argument("--data", default=None, help="active_matter folder (default: $THE_WELL_DATA_DIR/active_matter)")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--tag", required=True, help="suffix for the output files, e.g. e29 or e100")
    args = ap.parse_args()
    data_dir = args.data or Path(os.environ.get("THE_WELL_DATA_DIR", ".")) / "active_matter"
    os.makedirs(args.out, exist_ok=True)

    results = {}
    for item in args.models:
        name, _, path = item.rpartition("=")  # names may contain "=", e.g. "Slow SVReg K=8192"
        if not name or not path:
            raise SystemExit(f"expected Name=path.npz, got {item!r}")
        X, y, _ = load(path, data_dir)
        results[name] = diagnose(X, y)
        s = results[name][0]
        print(f"{name}: scale {s['scale']:.3g}  rank raw {s['rank_raw']:.1f} std {s['rank_std']:.1f}"
              f"  PCs 90/99 {s['n90']}/{s['n99']}  linear {s['linear']:.4f}  kNN {s['knn']:.4f}", flush=True)

    out = Path(args.out)
    with open(out / f"collapse_{args.tag}.csv", "w", newline="") as f:
        fields = ["model", "scale", "rank_raw", "rank_std", "n90", "n99", "linear", "knn"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, (stats, _, _) in results.items():
            writer.writerow({"model": name, **stats})
    np.savez(out / f"curves_{args.tag}.npz",
             **{f"{name}__curve": c for name, (_, _, c) in results.items()},
             **{f"{name}__eig": e for name, (_, e, _) in results.items()})
    plot_spectra(results, out / f"spectra_{args.tag}")
    plot_pcs(results, out / f"pcs_{args.tag}")
    print(f"wrote {out}/collapse_{args.tag}.csv, spectra_{args.tag}.pdf, pcs_{args.tag}.pdf")


if __name__ == "__main__":
    main()
