"""Latent-PCA comparison of the four 100-epoch runs (SVReg-paper style, no probe bars).

One column per model, all panels on the same axes, so the spread of each embedding can be compared.
Top row coloured by alpha, bottom row by zeta. Header: scale (std per dimension, val) and effective
rank (standardized, train). Wraps make_latent_pca.py.
Usage (from the repo root):
    .venv/bin/python report/figures/make_latent_pca_e100.py [--with-svreg] [--with-vicreg] [--only alpha|zeta]
Writes report/figures/latent_pca_e100[_vicreg][_svreg][_alpha|_zeta].{pdf,png}. --only draws a single row. The flags add the collapsed
baselines as the first columns: SVReg (30 epochs, conv predictor) and VICReg (29 epochs, gated).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NPZ = os.path.join(REPO, "all_npzs")

RUNS = [  # (label, file); all trained for 100 epochs
    ("Slow SVReg", "slow_svreg_100ep_epoch0080.npz"),
    ("Slow SVReg K=8192", "slow_svreg_8192"),
    ("Greedy", "greedy-ep100_embedding_bulk.npz"),
    ("Anti-cluster", "anti_cluster_100ep_epoch0078.npz"),
]

out = "latent_pca_e100"
if "--with-vicreg" in sys.argv:  # gated predictor, 29 epochs
    RUNS.insert(0, ("VICReg (29 ep)", "gated-vicreg-ep29"))
    out += "_vicreg"
if "--with-svreg" in sys.argv:  # conv predictor, 30 epochs
    RUNS.insert(0, ("SVReg (30 ep)", "svreg_baseline_30ep_epoch0030.npz"))
    out += "_svreg"
only = []
if "--only" in sys.argv:
    target = sys.argv[sys.argv.index("--only") + 1]
    only = ["--only", target]
    out += f"_{target}"

subprocess.run([sys.executable, os.path.join(HERE, "make_latent_pca.py"), REPO,
                os.path.join(HERE, out), "--no-bars", *only,
                *[f"{name}={os.path.join(NPZ, f)}" for name, f in RUNS]], check=True)
