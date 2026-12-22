"""Latent-PCA figure in the style of the SVReg paper: framed PCA panel per method + probe bars.

PCA of the RAW embeddings (fit on train, shown on val), same axis limits for every panel, so a
collapsed encoder shows as a dot. Header: scale (std per dimension, val) and effective rank
(standardized, train) from collapse_plots.diagnose. Probes as score.py (settings picked on val).
Usage: python latent_figure.py REPO OUT_STEM "Name=emb.npz" ...
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

args = sys.argv[1:]
bars = "--no-bars" not in args
args = [a for a in args if a != "--no-bars"]
TARGETS = ((0, "$\\alpha$", "plasma"), (1, "$\\zeta$", "viridis"))
if "--only" in args:  # one row: --only alpha or --only zeta (implies --no-bars)
    i = args.index("--only")
    TARGETS = tuple(t for t in TARGETS if t[0] == {"alpha": 0, "zeta": 1}[args[i + 1]])
    bars = False
    del args[i:i + 2]
rows = len(TARGETS)
repo, out = args[0], args[1]
runs = [a.rsplit("=", 1) for a in args[2:]]
sys.path.insert(0, repo)
from collapse_plots import diagnose  # noqa: E402
from score import NEIGHBOURS, PENALTIES, SPLITS, probe, standardize  # noqa: E402

COLOURS = {"SVReg": "#7f7f7f", "Slow SVReg": "#0072B2", "Greedy": "#009E73", "Anti-cluster": "#D55E00",
           "VICReg": "#CC79A7", "Slow SVReg K=8192": "#56B4E9"}


def colour(name):
    """Method colour by the longest matching name prefix, so labels like 'Greedy (29 ep)' work."""
    keys = [k for k in COLOURS if name.startswith(k)]
    return COLOURS[max(keys, key=len)] if keys else "#444444"

res = {}
for name, path in runs:
    d = np.load(path)
    X = {s: d[f"X_{s}"].astype(np.float64) for s in SPLITS}
    y_raw = {s: d[f"y_{s}"].astype(np.float64) for s in SPLITS}
    stats, _, _ = diagnose(X, y_raw)
    Z, y = standardize(X), standardize(y_raw)
    _, lin = probe(lambda a: Ridge(alpha=a), PENALTIES, Z, y, "val")
    _, knn = probe(lambda k: KNeighborsRegressor(n_neighbors=k), NEIGHBOURS, Z, y, "val")
    pcs = PCA(n_components=2).fit(X["train"]).transform(X["val"])
    res[name] = dict(pcs=pcs, y=y_raw["val"], scale=stats["scale"], rank=stats["rank_std"],
                     mse=np.concatenate([lin, knn]))
    print(name, "scale", f"{stats['scale']:.3g}", "rank", f"{stats['rank_std']:.1f}", "mse", np.round(res[name]["mse"], 4))

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "axes.linewidth": 0.6})
names = list(res)
allp = np.concatenate([r["pcs"] for r in res.values()])
lo, hi = allp.min(axis=0), allp.max(axis=0)
pad = 0.06 * (hi - lo)
xlim, ylim = (lo[0] - pad[0], hi[0] + pad[0]), (lo[1] - pad[1], hi[1] + pad[1])
single = len(names) == 1  # own axes: show tick values so the absolute scale is visible
if bars:
    fig = plt.figure(figsize=(7.0, 3.3))
    g = fig.add_gridspec(2, len(names) + 3, width_ratios=[1] * len(names) + [0.06, 0.42, 1.3],
                         wspace=0.08, hspace=0.12, left=0.035, right=0.995, top=0.86, bottom=0.12)
else:
    fig = plt.figure(figsize=(1.55 * len(names) + 0.9 + 0.5 * single, 3.3 if rows == 2 else 1.95))
    g = fig.add_gridspec(rows, len(names) + 1, width_ratios=[1] * len(names) + [0.06],
                         wspace=0.08, hspace=0.25 if single else 0.12,
                         top=0.86 if rows == 2 else 0.74, bottom=(0.08 if single else 0.04) * (2 / rows),
                         left=0.26 if single else 0.06, right=0.86 if single else 0.93)

for row, (col, lab, cmap) in enumerate(TARGETS):
    for k, n in enumerate(names):
        r = res[n]
        ax = fig.add_subplot(g[row, k])
        sc = ax.scatter(r["pcs"][:, 0], r["pcs"][:, 1], c=r["y"][:, col], cmap=cmap, s=0.7, alpha=0.8,
                        linewidths=0, rasterized=True)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        if single:
            ax.ticklabel_format(style="sci", scilimits=(0, 0))
            ax.tick_params(labelsize=5, length=2, pad=1)
            for t in (ax.xaxis, ax.yaxis):
                t.get_offset_text().set_fontsize(5)
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(colour(n))
            sp.set_linewidth(1.6)
        if row == 0:
            ax.set_title(n, color=colour(n), fontweight="bold", pad=10)
            scale = f"{r['scale']:.0e}".replace("e-0", "e-") if r["scale"] < 1e-2 else f"{r['scale']:.2f}"
            ax.text(0.5, 1.02, f"scale {scale} · rank {r['rank']:.1f}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=6)
        if k == 0:
            ax.set_ylabel(f"colour = {lab}", fontsize=7)
    cax = fig.add_subplot(g[row, len(names)])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    cb.set_label(lab, labelpad=1)
if bars:
    fig.text(0.33, 0.955, "(a) latent PCA, validation windows (same axes for all panels)", ha="center", fontsize=7.5)
else:
    fig.text(0.5, 0.965 if rows == 2 else 0.95, "latent PCA, validation windows" + ("" if single else " (same axes for all panels)"),
             ha="center", fontsize=7.5)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    print("wrote", out)
    sys.exit()

ax = fig.add_subplot(g[:, len(names) + 2])
w = 0.8 / len(names)
for k, n in enumerate(names):
    xs = np.arange(4) + (k - (len(names) - 1) / 2) * w
    ax.bar(xs, res[n]["mse"], w, color=colour(n), label=n)
    for x_, v in zip(xs, res[n]["mse"]):
        ax.text(x_, v + 0.004, f"{v:.2f}".lstrip("0"), ha="center", va="bottom", fontsize=4.8, rotation=90)
ax.set_xticks(range(4), ["linear\n$\\alpha$", "linear\n$\\zeta$", "kNN\n$\\alpha$", "kNN\n$\\zeta$"])
ax.set_ylabel("Validation MSE", labelpad=2)
ax.set_ylim(0, max(0.3, 1.12 * max(r["mse"].max() for r in res.values())))
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("(b) Probe error", fontsize=7.5, pad=10)

for ext in ("pdf", "png"):
    fig.savefig(f"{out}.{ext}", dpi=300)
print("wrote", out)
