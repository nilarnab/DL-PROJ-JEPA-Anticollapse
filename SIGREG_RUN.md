# SIGReg — isolated experiment

This experiment adds only SIGReg-specific paths. The original `train_baseline.py`,
`src/config.py`, `src/losses/__init__.py`, `README.md`, trainer, YAML, existing HPC
scripts and scorer remain untouched. The new entry point imports `SIGRegLoss`
directly and reuses `seed_everything`, the model builder, data loaders and Trainer.
It uses global flattening, shared fresh unit directions and the existing course
hyperparameters. Comments are numbered for later study.

## 1. Install files on the local branch

Copy the five files in this archive into their matching locations in the project
root. Replace only the existing `src/losses/sigreg.py` (and the other SIGReg-specific
files if already present). If you previously edited shared files, inspect first:

```bash
git status
git diff main -- train_baseline.py src/config.py src/losses/__init__.py README.md
```

Only if all those differences are your own previous SIGReg integration edits,
and you no longer need them, restore the shared files from the original main:

```bash
git restore --source=main --staged --worktree -- train_baseline.py src/config.py src/losses/__init__.py README.md
```

Do not use this command if it would discard unrelated work. Remove any obsolete
SIGReg-only scripts from earlier attempts only if you no longer need them.

```bash
git add src/losses/sigreg.py train_sigreg.py tests/test_sigreg.py hpc/run_sigreg.sh SIGREG_RUN.md
git diff --cached --stat
git commit -m "Add isolated SIGReg baseline experiment"
git push -u origin sigreg-baseline
```

Check `git diff --name-only main...HEAD` and `git diff --name-only main HEAD`.
The latter should show no shared-file differences if main has not changed. If
previous commits modified shared files, the restore needs to be committed too.
No Git operations are performed by this archive.

## 2. Set up NYU HPC (Open OnDemand CPU session)

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
git fetch origin
git switch sigreg-baseline
git pull --ff-only origin sigreg-baseline
export PROJECT_DIR="$PWD"
export THE_WELL_DATA_DIR="$PWD/data"
mkdir -p logs
```

If the local HPC branch does not exist, use `git switch --track origin/sigreg-baseline`.
If needed, follow the original README for `hpc/setup_cpu.sh` and dataset download.
Do not copy the Mac virtual environment or `.git` archive metadata to HPC.

## 3. Unit tests (CPU)

```bash
.venv/bin/python -m pytest -q tests/test_sigreg.py
```

Checks include projection shapes, unit directions, collapsed loss, Gaussian
samples, gradients, coefficients, YAML configuration and invalid inputs.

## 4. Smoke test (A100)

```bash
sbatch --time=00:30:00 hpc/run_sigreg.sh smoke
```

Inspect `squeue -u "$USER"`, `sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode`
and `logs/jepa_sigreg_JOB_ID.out` / `.err` (replace JOB_ID). Confirm COMPLETED,
exit 0:0 and `checkpoints/sigreg-smoke/epoch-0001.pt`. The smoke test uses 10 train
batches and 3 validation batches; it is not a scientific baseline result.

## 5. Full run (30 epochs, original configuration)

```bash
sbatch hpc/run_sigreg.sh full
```

The script saves every epoch and resumes the latest complete epoch checkpoint
on requeue or a later submission. It resumes epoch-level state, not exact RNG or
mid-epoch state. Do not submit two jobs using the same run directory. A 24-hour
job allocation may not finish all epochs; inspect status and resubmit if needed.
Check `checkpoints/sigreg-baseline/epoch-0030.pt` before evaluation.

## 6. Frozen embeddings and validation regression scores

```bash
sbatch --time=04:00:00 hpc/run_sigreg.sh eval
```

After successful completion:

```bash
cat checkpoints/sigreg_validation_scores.txt
```

The existing extractor exports all required train/validation/test windows;
the existing scorer reports validation MSE for alpha and zeta (linear and kNN).
The test split is not scored until final model selection. The final selected
archive can be evaluated once with:

```bash
.venv/bin/python score.py --test --data "$THE_WELL_DATA_DIR/active_matter" checkpoints/sigreg_baseline_epoch30.npz
```

## 7. Study references

`src/losses/sigreg.py`: 1 initialization; 2 flatten; 3 unit directions; 4 project;
5.1–5.7 characteristic function and Epps–Pulley; 6.1–6.8 combined loss.
`train_sigreg.py`: 00 objective; 01 config; 02 loaders; 03 model; 04 SIGReg;
05 Trainer; 06 fit. `hpc/run_sigreg.sh`: 01 paths; 02 run choice; 03 resume;
04 training; 05 export; 06 scoring.

Limitations: actual GPU training and numerical tests must run on NYU HPC. Global
SIGReg sees the physical minibatch (8), not the gradient-accumulation size (256).
No changes are made to the existing loader, optimizer, checkpoint or scorer logic.
