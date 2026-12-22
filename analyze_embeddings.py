"""Diagnose how anti-collapse regularization reshapes frozen embeddings.

Usage: python analyze_embeddings.py [--data DIR] [--dims 2 4 8 ...] [--save spectra.npz] a.npz b.npz ...

Reads the .npz files that score.py scores and, for each one, prints:
  1. Spectrum: how many directions the embedding actually uses. The effective rank
     (exp of the entropy of the normalized covariance eigenvalues) and the
     participation ratio of the raw and the standardized train embeddings, and how
     many principal components hold 90% and 99% of the variance.
  2. Collapsed baseline: the MSE of always predicting the train mean, which is what a
     fully collapsed encoder would score (about 1.0, since labels are standardized).
  3. Probes on the top-n principal components of the standardized embeddings, as
     score.py standardizes them. "kNN white" rescales each component to unit variance
     first, which is roughly what the regularizers do to the embedding.
     If kNN improves when only the top components are kept, the low-variance
     directions were adding noise to the distances.
     The last row uses all components, so it reproduces score.py's val numbers.

As in score.py, hyperparameters are chosen on val and reported on val; the test split
is loaded for the id checks but never scored.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from score import NEIGHBOURS, PENALTIES, SPLITS, load, probe, standardize

DEFAULT_DIMS = (2, 4, 8, 16, 32, 64, 128, 256)


def spectrum(X):
    """Covariance eigenvalues, largest first, and summaries of how spread out they are."""
    eig = np.linalg.eigvalsh(np.cov(X, rowvar=False))[::-1].clip(min=0)
    p = eig / eig.sum()
    nonzero = p[p > 0]
    cumulative = np.cumsum(p)
    return eig, {
        "eff_rank": float(np.exp(-(nonzero * np.log(nonzero)).sum())),
        "participation": float(eig.sum() ** 2 / (eig ** 2).sum()),
        "n90": int(np.searchsorted(cumulative, 0.90) + 1),
        "n99": int(np.searchsorted(cumulative, 0.99) + 1),
    }


def probes(Z, y):
    linear = probe(lambda p: Ridge(alpha=p), PENALTIES, Z, y, "val")
    knn = probe(lambda k: KNeighborsRegressor(n_neighbors=k), NEIGHBOURS, Z, y, "val")
    return linear, knn


def analyze(path, data_dir, dims):
    X, y, num_frames = load(path, data_dir)
    d = X["train"].shape[1]
    raw_std = X["train"].std(axis=0)
    dead = int((raw_std < 1e-6 * raw_std.max()).sum())
    eig_raw, raw = spectrum(X["train"])

    X, y = standardize(X), standardize(y)
    eig_std, std = spectrum(X["train"])
    baseline = (y["val"] ** 2).mean(axis=0)  # predicting 0, the standardized train mean

    print(f"\n== {path}  (F={num_frames}, d={d})")
    print(f"spectrum   effective rank: raw {raw['eff_rank']:.1f}, standardized {std['eff_rank']:.1f}"
          f"   participation ratio: raw {raw['participation']:.1f}, standardized {std['participation']:.1f}")
    print(f"           standardized components for 90% / 99% of variance: {std['n90']} / {std['n99']}"
          f"   dead dimensions: {dead}")
    print(f"collapsed baseline (predict mean)   α {baseline[0]:.4f}   ζ {baseline[1]:.4f}   avg {baseline.mean():.4f}")

    pca = PCA().fit(X["train"])
    Z = {s: pca.transform(X[s]) for s in SPLITS}
    scale = np.sqrt(pca.explained_variance_).clip(min=1e-12)
    print(f"{'PCs':>5} {'var %':>6} {'linear α':>9} {'linear ζ':>9} {'linear':>7}"
          f" {'kNN α':>7} {'kNN ζ':>7} {'kNN':>7} {'k':>3} {'kNN white':>10}")
    for n in sorted({n for n in dims if n < d} | {d}):
        Zn = {s: Z[s][:, :n] for s in SPLITS}
        (_, lin), (k, knn) = probes(Zn, y)
        white = {s: Zn[s] / scale[:n] for s in SPLITS}
        _, knn_white = probe(lambda kk: KNeighborsRegressor(n_neighbors=kk), NEIGHBOURS, white, y, "val")
        explained = 100 * pca.explained_variance_ratio_[:n].sum()
        print(f"{n:5d} {explained:6.1f} {lin[0]:9.4f} {lin[1]:9.4f} {lin.mean():7.4f}"
              f" {knn[0]:7.4f} {knn[1]:7.4f} {knn.mean():7.4f} {k:3d} {knn_white.mean():10.4f}")
    return eig_raw, eig_std


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--data", default=None, help="active_matter folder (default: $THE_WELL_DATA_DIR/active_matter)")
    ap.add_argument("--dims", type=int, nargs="+", default=DEFAULT_DIMS, help="numbers of principal components to probe")
    ap.add_argument("--save", default=None, help="write every file's eigenvalues to this .npz, for plotting")
    args = ap.parse_args()
    data_dir = args.data or Path(os.environ.get("THE_WELL_DATA_DIR", ".")) / "active_matter"

    spectra = {}
    for path in args.paths:
        try:
            eig_raw, eig_std = analyze(path, data_dir, args.dims)
        except Exception as error:  # report every file, never stop the batch
            print(f"\n== {path}  failed: {type(error).__name__}: {error}")
            continue
        name = Path(path).stem
        spectra[f"{name}__raw"], spectra[f"{name}__std"] = eig_raw, eig_std
    if args.save and spectra:
        np.savez(args.save, **spectra)
        print(f"\nwrote eigenvalues to {args.save}")


if __name__ == "__main__":
    main()
