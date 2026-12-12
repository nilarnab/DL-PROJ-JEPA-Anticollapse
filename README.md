# Active-Matter JEPA Anti-Collapse Project

This repository starts with a modular reproduction of the convolutional JEPA +
VICReg baseline. Experiment entry points assemble reusable components from
`src/`; the training loop does not contain loss- or architecture-specific
branches.

## Setup

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q
```

Set `THE_WELL_DATA_DIR` to the directory containing `active_matter/`, or pass
that folder directly with `--data`.

## Train the baseline

```bash
.venv/bin/python train_baseline.py \
  --data "/scratch/$USER/DL-PROJ-JEPA-Anticollapse/data/active_matter"
```

Overrides are accepted as trailing dot-list arguments:

```bash
.venv/bin/python train_baseline.py \
  --data /path/to/active_matter \
  train.num_epochs=1
```

By default, training keeps only `checkpoints/<run-name>/best.pt`, replacing it
whenever validation loss improves. To retain periodic epoch checkpoints instead,
set `train.save_best_only=false`; `train.save_every` then controls their frequency.

## Export and score frozen embeddings

```bash
.venv/bin/python -m src.evaluation.extract_embeddings \
  /path/to/checkpoint.pt \
  --data /path/to/active_matter \
  --output checkpoints/baseline_embeddings.npz

.venv/bin/python score.py \
  --data /path/to/active_matter \
  checkpoints/baseline_embeddings.npz
```

The course-provided `score.py` and `train_activematter_fall26.yaml` are kept
unchanged.

## HPC workflow

Open an Open OnDemand CPU session, then enter the project directory:

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
pwd
mkdir -p logs
```

Install `uv` in your user account if it is unavailable, then make its executable
visible in the current shell:

```bash
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
uv --version
```

Create the Python 3.11 environment, install the requirements, and run the CPU
test suite using the checked-in setup script:

```bash
export PROJECT_DIR="$PWD"
bash hpc/setup_cpu.sh
```

The tests use synthetic data and do not train the model or consume GPU hours.

### Download the active-matter dataset

Check scratch capacity and install the current Hugging Face CLI:

```bash
df -h "/scratch/$USER"
uv pip install --python .venv/bin/python -U huggingface_hub
```

Download the exact dataset named in the project brief. Keeping it under an
`active_matter` directory gives the layout expected by the loader and scorer:

```bash
PROJECT_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
mkdir -p "$PROJECT_DIR/data/active_matter"
export HF_HOME="/scratch/$USER/.cache/huggingface"

.venv/bin/hf download polymathic-ai/active_matter \
  --repo-type dataset \
  --local-dir "$PROJECT_DIR/data/active_matter"
```

Verify that all three splits contain HDF5 files and that the download has the
expected total size:

```bash
bash -c 'set -euo pipefail
ROOT="/scratch/$USER/DL-PROJ-JEPA-Anticollapse/data/active_matter"
fail() { echo "NOT READY: $1" >&2; exit 1; }

for SPLIT in train valid test; do
  DIR="$ROOT/data/$SPLIT"
  [[ -d "$DIR" ]] || fail "missing $DIR"
  find "$DIR" -type f \( -name "*.h5" -o -name "*.hdf5" \) \
    -print -quit | grep -q . || fail "no HDF5 files in $DIR"
done

SIZE_KB=$(du -sk "$ROOT" | awk "{print \$1}")
[[ "$SIZE_KB" -ge 50000000 ]] || fail "dataset is too small: ${SIZE_KB} KB"

COUNT=$(find "$ROOT/data" -type f \
  \( -name "*.h5" -o -name "*.hdf5" \) | wc -l)
echo "ALL GOOD: active_matter is complete"
echo "HDF5 files: $COUNT"
du -sh "$ROOT"
'
```

Submit the bounded A100 test from the same CPU session:

```bash
export THE_WELL_DATA_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse/data"

bash hpc/submit_smoke.sh
```

The command prints a Slurm job ID. Assign it to `SMOKE_JOB_ID`, then monitor
the queue and log:

```bash
SMOKE_JOB_ID=12345  # replace with the submitted job ID
squeue -j "$SMOKE_JOB_ID"
tail -f "logs/jepa_smoke_${SMOKE_JOB_ID}.out"
```

Press `Ctrl+C` to stop following the log; this does not stop the job. Progress
bars are written to the `.err` file by `tqdm` and are not necessarily errors.
After the job leaves the queue, verify its final state and checkpoint:

```bash
sacct -j "$SMOKE_JOB_ID" --format=JobID,State,Elapsed,ExitCode
cat "logs/jepa_smoke_${SMOKE_JOB_ID}.err"
ls -lh "/scratch/$USER/DL-PROJ-JEPA-Anticollapse/checkpoints/baseline-smoke/best.pt"
```

The job must report `COMPLETED` with exit code `0:0` before continuing.

### Run the complete VICReg baseline

Submit the complete 100-epoch baseline only after the smoke test passes:

```bash
export THE_WELL_DATA_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse/data"
bash hpc/submit_train.sh
```

Monitor it using the printed job ID:

```bash
FULL_JOB_ID=12346  # replace with the submitted job ID
squeue -j "$FULL_JOB_ID"
tail -f "logs/jepa_vicreg_${FULL_JOB_ID}.out"
```

Check final status and the last checkpoint:

```bash
sacct -j "$FULL_JOB_ID" --format=JobID,State,Elapsed,ExitCode
cat "logs/jepa_vicreg_${FULL_JOB_ID}.err"
ls -lh "/scratch/$USER/DL-PROJ-JEPA-Anticollapse/checkpoints/noise-std-1.0/best.pt"
```

The full job is submitted with Slurm requeue enabled. If a spot instance is
preempted and the job starts again, it automatically resumes from `best.pt`.
Periodic `epoch-*.pt` checkpoints from `train.save_best_only=false` remain
supported as a fallback.

### Export embeddings from the best checkpoint

First confirm that training completed successfully and that the best checkpoint
selected by validation loss exists:

```bash
export PROJECT_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
export THE_WELL_DATA_DIR="$PROJECT_DIR/data"
export BEST_CHECKPOINT="$PROJECT_DIR/checkpoints/noise-std-1.0/best.pt"
export EMBEDDINGS_FILE="$PROJECT_DIR/checkpoints/vicreg_baseline_best.npz"

bash -c 'set -euo pipefail
[[ -s "$BEST_CHECKPOINT" ]] || {
  echo "Missing best checkpoint: $BEST_CHECKPOINT" >&2
  exit 1
}
ls -lh "$BEST_CHECKPOINT"
'
```

Submit embedding extraction as a separate A100 job:

```bash
mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/checkpoints"

EMBED_JOB_ID=$(sbatch --parsable \
  --job-name=jepa-embed \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=04:00:00 \
  --chdir="$PROJECT_DIR" \
  --output="$PROJECT_DIR/logs/jepa_embed_%j.out" \
  --error="$PROJECT_DIR/logs/jepa_embed_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$THE_WELL_DATA_DIR\"

    \"$PROJECT_DIR/.venv/bin/python\" -c \
      \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    \"$PROJECT_DIR/.venv/bin/python\" -m src.evaluation.extract_embeddings \
      \"$BEST_CHECKPOINT\" \
      --data \"$THE_WELL_DATA_DIR/active_matter\" \
      --output \"$EMBEDDINGS_FILE\" \
      --device cuda \
      --workers 12
  ")

echo "Submitted embedding extraction: $EMBED_JOB_ID"
```

Monitor the job and verify that it produced the `.npz` file:

```bash
squeue -j "$EMBED_JOB_ID"
tail -f "$PROJECT_DIR/logs/jepa_embed_${EMBED_JOB_ID}.out"

# Run these after the job leaves the queue.
sacct -j "$EMBED_JOB_ID" --format=JobID,State,Elapsed,ExitCode
cat "$PROJECT_DIR/logs/jepa_embed_${EMBED_JOB_ID}.err"
ls -lh "$EMBEDDINGS_FILE"
```

The job must report `COMPLETED` with exit code `0:0`. From the CPU session, run
the course-provided scorer on the validation split:

```bash
cd "$PROJECT_DIR"

.venv/bin/python score.py \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  "$EMBEDDINGS_FILE"
```

Use the test split only for the final selected submission:

```bash
.venv/bin/python score.py \
  --test \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  "$EMBEDDINGS_FILE"
```

For the already-generated 30-epoch VICReg baseline archive, run the scorer from
the OOD CPU session with the project virtual environment:

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"

.venv/bin/python score.py \
  --test \
  --data "$PWD/data/active_matter" \
  "/scratch/$USER/fall26/embeddings/vicreg_epoch30.npz"
```

The final line beginning with `receipt` is the receipt associated with that
exact `.npz` file and `score.py` version.

### HPC submission-script reference

Run all commands in this section from the project root in the OOD CPU session:

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
source .venv/bin/activate
export THE_WELL_DATA_DIR="$PWD/data"
```

Slow SVReg jobs also require W&B. The package is installed by
`hpc/setup_cpu.sh`; authenticate once before submitting those jobs:

```bash
wandb login
```

Every submission writes standard output and error logs under `logs/`. Progress
bars from `tqdm` appear in the `.err` file and do not by themselves indicate a
failure.

#### Baseline smoke test

```bash
bash hpc/submit_smoke.sh
```

This submits a bounded one-epoch VICReg test and creates:

```text
logs/jepa_smoke_<job-id>.out
logs/jepa_smoke_<job-id>.err
checkpoints/baseline-smoke/best.pt
```

#### Complete VICReg baseline

```bash
bash hpc/submit_train.sh
```

This submits the complete baseline training job and creates or updates:

```text
logs/jepa_vicreg_<job-id>.out
logs/jepa_vicreg_<job-id>.err
checkpoints/noise-std-1.0/best.pt
```

If periodic checkpoint saving is enabled through the training configuration, it
also creates `checkpoints/noise-std-1.0/epoch-*.pt`.

#### Ordinary Slow SVReg: training only

Run a short smoke test:

```bash
bash hpc/submit_slow_svreg.sh smoke
```

Run complete training:

```bash
bash hpc/submit_slow_svreg.sh full
```

The full job creates:

```text
logs/slow_svreg_<job-id>.out
logs/slow_svreg_<job-id>.err
checkpoints/<job-id>-slow-svreg/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt       up to eight ranked checkpoints
└── wandb/                       local W&B run data
results/<job-id>-slow-svreg/
└── projections.json             first 32 training batches per epoch
```

The smoke run uses `<job-id>-slow-svreg-smoke` for its checkpoint directory;
its projection file remains under `results/<job-id>-slow-svreg/`. This script
trains only; it does not extract embeddings or run the scorer.

#### Ordinary Slow SVReg: complete pipeline

```bash
bash hpc/submit_slow_svreg_pipeline.sh
```

The defaults are batch size `8`, window size `4`, and `29` epochs. They can be
changed when submitting, for example:

```bash
bash hpc/submit_slow_svreg_pipeline.sh \
  --batch-size 16 \
  --window-size 4 \
  --epochs 40
```

The pipeline trains, selects `best.pt`, extracts embeddings, and runs
`score.py --test`. It creates:

```text
logs/slow_svreg_pipeline_<job-id>.out
logs/slow_svreg_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt       up to eight ranked checkpoints
├── embeddings.npz
├── score.txt                    score table and receipt
└── wandb/
results/<job-id>-slow-svreg/
└── projections.json
```

The embedding and score files are produced only after training finishes
successfully. If Slurm stops the job at its time limit during training, evaluate
the saved checkpoint separately with `submit_checkpoint_evaluation.sh`.

#### EMA-teacher Slow SVReg ablation

This separate ablation uses the ordinary Slow SVReg loss and gated residual
predictor, but computes target embeddings with a frozen teacher encoder. After
each optimizer update, the teacher parameters are updated from the online
encoder with exponential moving average (EMA). Downstream embeddings are
exported from the EMA teacher.

Run the complete pipeline with:

```bash
bash hpc/submit_slow_svreg_ema_pipeline.sh
```

Defaults are batch size `8`, window size `4`, `29` epochs, a 24-hour wall time,
and EMA decay `0.996`. For example:

```bash
bash hpc/submit_slow_svreg_ema_pipeline.sh \
  --epochs 100 \
  --max-hours 48 \
  --ema-decay 0.996
```

The pipeline selects and scores the best validation checkpoint. It creates:

```text
logs/slow-svreg-ema-d0p996_pipeline_<job-id>.out
logs/slow-svreg-ema-d0p996_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-ema-d0p996/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt       up to eight ranked validation checkpoints
├── epoch-0010.pt, epoch-0020.pt, ...
├── epoch-0029.pt                 when the run reaches epoch 29
├── embeddings.npz               EMA teacher embeddings
├── score.txt
└── wandb/
```

Every checkpoint contains both the online and EMA target encoders, plus the
optimizer, scheduler, epoch, global step, configuration, and validation losses.
Projection logging is disabled by default and can be enabled with
`--projection-log-batches N`.

##### Guided Slow SVReg + EMA teacher

This combines the guided `8192 -> 1024` direction selection with the EMA target
encoder. Run its complete pipeline with:

```bash
bash hpc/submit_slow_svreg_guided_ema_pipeline.sh
```

Defaults are batch size `8`, window size `4`, `29` epochs, candidate ratio `8`,
`1024` selected directions, EMA decay `0.996`, and projection logging disabled.
A longer run can be submitted with:

```bash
bash hpc/submit_slow_svreg_guided_ema_pipeline.sh \
  --epochs 100 \
  --max-hours 48
```

It creates:

```text
logs/guided-ema-k1024-r8-d0p996_pipeline_<job-id>.out
logs/guided-ema-k1024-r8-d0p996_pipeline_<job-id>.err
checkpoints/<job-id>-guided-ema-k1024-r8-d0p996/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt
├── epoch-0010.pt, epoch-0020.pt, ...
├── epoch-0029.pt
├── embeddings.npz
├── score.txt
└── wandb/
```

##### Quantile Slow SVReg + EMA teacher

This combines the quantile-shape loss with the EMA target encoder. Run its
complete pipeline with:

```bash
bash hpc/submit_slow_svreg_quantile_ema_pipeline.sh
```

Defaults are batch size `8`, window size `4`, `29` epochs, quantile coefficient
`1.0`, `1024` directions, and EMA decay `0.996`. It records projections for the
first 32 training batches per epoch by default. Disable them with
`--projection-log-batches 0`.

```bash
bash hpc/submit_slow_svreg_quantile_ema_pipeline.sh \
  --epochs 100 \
  --max-hours 48
```

It creates:

```text
logs/slow-svreg-quantile-ema-q1p0-d0p996_pipeline_<job-id>.out
logs/slow-svreg-quantile-ema-q1p0-d0p996_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-quantile-ema-q1p0-d0p996/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt
├── epoch-0010.pt, epoch-0020.pt, ...
├── epoch-0029.pt
├── embeddings.npz
├── score.txt
└── wandb/
results/<job-id>-slow-svreg-quantile-ema-q1p0-d0p996/
└── projections.json
```

Both pipelines score the best validation checkpoint and export embeddings from
its EMA target encoder. Their checkpoints contain both encoders and all state
needed to resume training.

#### Wide Slow SVReg: 8,192 random directions

This control uses ordinary Slow SVReg with all 8,192 random directions in the
differentiable loss. It does not perform guided selection. Run the complete
pipeline with:

```bash
bash hpc/submit_slow_svreg_pipeline_numslice_8times.sh
```

The defaults are batch size `8`, window size `4`, `29` epochs, and projection
logging disabled. Batch size, window size, and epochs are configurable:

```bash
bash hpc/submit_slow_svreg_pipeline_numslice_8times.sh \
  --batch-size 8 \
  --window-size 4 \
  --epochs 29 \
  --max-hours 24
```

`--max-hours N` controls the Slurm wall-time request and defaults to `24`.
For example, a 100-epoch, 48-hour run is:

```bash
bash hpc/submit_slow_svreg_pipeline_numslice_8times.sh \
  --epochs 100 \
  --max-hours 48
```

Projection logging is opt-in because every recorded sample contains 8,192
values. Enabling it records only the first four batches per epoch:

```bash
bash hpc/submit_slow_svreg_pipeline_numslice_8times.sh \
  --log-projections
```

The pipeline creates uniquely named outputs:

```text
logs/slow_svreg_8192_pipeline_<job-id>.out
logs/slow_svreg_8192_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-8192/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt
├── epoch-0010.pt, epoch-0020.pt, ...
├── embeddings.npz
├── score.txt
└── wandb/
```

When `--log-projections` is enabled, it also creates:

```text
results/<job-id>-slow-svreg-8192/projections.json
```

#### Velocity + orientation Slow SVReg

This experiment retains the complete spatial and temporal fields but limits the
encoder input to the two velocity components and four orientation-tensor
components. Concentration and strain rate are excluded. The resulting input has
shape `(batch, 6, frames, 224, 224)` and the latent dimension remains 128.

Run a short training-only smoke test:

```bash
bash hpc/submit_slow_svreg_velocity_orientation.sh smoke
```

Run complete training without embedding extraction:

```bash
bash hpc/submit_slow_svreg_velocity_orientation.sh full
```

Full training defaults to batch size `8`, window size `4`, and `29` epochs. The
smoke mode always uses one bounded epoch. Options can be provided explicitly:

```bash
bash hpc/submit_slow_svreg_velocity_orientation.sh full \
  --batch-size 16 \
  --window-size 4 \
  --epochs 29
```

The complete training-only job creates:

```text
logs/vo_slow_svreg_<job-id>.out
logs/vo_slow_svreg_<job-id>.err
checkpoints/<job-id>-slow-svreg-velocity-orientation/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt
├── epoch-0010.pt, epoch-0020.pt, ...
└── wandb/
results/<job-id>-slow-svreg-velocity-orientation/
└── projections.json
```

Run the end-to-end training, embedding, and scoring pipeline with:

```bash
bash hpc/submit_slow_svreg_velocity_orientation_pipeline.sh
```

It also accepts `--batch-size N`, `--window-size 4|16`, and `--epochs N`, with
defaults of `8`, `4`, and `29`. In addition to the training outputs above, a
successful pipeline creates:

```text
logs/vo_slow_svreg_pipeline_<job-id>.out
logs/vo_slow_svreg_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-velocity-orientation/
├── embeddings.npz
└── score.txt
```

The selected field names and six-channel encoder configuration are stored in
every checkpoint, so embedding extraction automatically uses the same fields.

#### Guided-sampling Slow SVReg: training only

Run a short smoke test:

```bash
bash hpc/submit_slow_svreg_guided_sample.sh smoke
```

Run complete training:

```bash
bash hpc/submit_slow_svreg_guided_sample.sh full
```

The full job creates:

```text
logs/guided_slow_svreg_<job-id>.out
logs/guided_slow_svreg_<job-id>.err
checkpoints/<job-id>-slow-svreg-guided-sample/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt       up to eight ranked checkpoints
└── wandb/
results/<job-id>-slow-svreg-guided-sample/
└── projections.json
```

The smoke run adds `-smoke` to its checkpoint directory name; its projection
file remains under `results/<job-id>-slow-svreg-guided-sample/`. This script
trains only; it does not extract embeddings or run the scorer.

#### Guided-sampling Slow SVReg: complete pipeline

```bash
bash hpc/submit_slow_svreg_guided_sample_pipeline.sh
```

The defaults are batch size `8`, window size `4`, `29` epochs, `K=1024`
selected directions, and an `8x` candidate multiplier. Override them with
`--batch-size N`, `--window-size 4|16`, `--epochs N`, `--num-slices K`, and
`--candidate-multiplier R`. Use `--max-hours N` to set the Slurm wall-time
request; its default is `24`. Projection JSON logging is disabled by default;
enable the first `N` batches per epoch with `--projection-log-batches N`.

Names include both `K` and the candidate ratio, so independently submitted
ablations cannot overwrite each other. For example, the default pipeline
creates:

```text
logs/guided-k1024-r8_pipeline_<job-id>.out
logs/guided-k1024-r8_pipeline_<job-id>.err
checkpoints/<job-id>-guided-k1024-r8/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt       up to eight ranked checkpoints
├── epoch-0010.pt, epoch-0020.pt, ...
├── epoch-0029.pt
├── best_embeddings.npz
├── best_score.txt
└── wandb/
```

The pipeline always extracts and scores `best.pt`, the checkpoint with the
lowest validation loss among all requested epochs. When the requested epoch
count is at least `29`, it also preserves `epoch-0029.pt` as a fixed milestone
for recovery and optional comparisons. Embeddings and scores are created only
if training finishes within the job.

When projection logging is enabled, its output is:

```text
results/<job-id>-guided-k1024-r8/projections.json
```

#### Stage 1: guided candidate-ratio sweep

Fix `K=1024` and submit the four candidate-ratio experiments `4`, `6`, `10`,
and `12` with one command:

```bash
bash hpc/submit_guided_ratio_sweep.sh
```

The sweep defaults to batch size `8`, window size `4`, `29` epochs, and no
projection JSON logging. It accepts `--batch-size N`, `--window-size 4|16`,
`--epochs N`, `--max-hours N`, and `--projection-log-batches N`, then forwards
the same values to all four pipelines. Each job is identified independently as
`<job-id>-guided-k1024-r<ratio>` and writes its own embeddings and score
receipt from the best validation checkpoint.

#### Stage 2: guided direction-count sweep

Fix the candidate multiplier at `8` and submit four experiments with
`K=512`, `1024`, `2048`, and `4096`:

```bash
bash hpc/submit_guided_num_slices_sweep.sh
```

The sweep defaults to batch size `8`, window size `4`, `29` epochs, and no
projection JSON logging. The shared ratio is exposed as a hyperparameter, so a
different value can be tested with `--candidate-multiplier N`. The other
supported options are `--batch-size N`, `--window-size 4|16`, `--epochs N`,
`--max-hours N`, and `--projection-log-batches N`.

Each job gets a separate directory named
`<job-id>-guided-k<num-slices>-r<ratio>` and automatically extracts and scores
its best validation checkpoint from the requested training epochs.

#### Analyze projection clumping by epoch

For a run where projection logging was enabled, summarize the values saved
immediately before SVReg computes their standard deviation:

```bash
.venv/bin/python -m src.evaluation.analyze_projection_clumping \
  results/<job-id>-slow-svreg-guided-sample/projections.json \
  --output results/<job-id>-projection-clumping.csv
```

The script streams the JSON instead of loading the complete file into memory.
For each epoch it reports the mean and median projected standard deviation, the
percentage below the SVReg floor, the normalized largest-gap score, and the
best two-cluster SSE improvement. Clumping percentages use the 95th percentile
of simulated unimodal Gaussian samples with the same batch size. The
`std>=1` columns specifically measure directions that pass SVReg's variance
floor but still appear clumped.

#### Slow SVReg + quantile-shape ablation

This ablation retains the ordinary, non-guided Slow SVReg configuration and
adds a quantile-shape loss on the same random projection directions. After
centering and standardizing each projected batch, the sorted values are matched
to fixed standard-normal quantiles. This penalizes separated piles that can
still satisfy SVReg's standard-deviation floor.

Run the complete training, embedding, and scoring pipeline with:

```bash
bash hpc/submit_slow_svreg_quantile_pipeline.sh
```

The defaults match the ordinary Slow SVReg comparison run: batch size `8`,
window size `4`, `29` epochs, latent dimension `128`, `K=1024`, gated residual
predictor, and quantile coefficient `1`. The coefficient can be changed with
`--quantile-coeff X`; batch size, window size, and epochs have their usual
options. `--max-hours N` controls the Slurm wall-time request and defaults to
`24`. After every training epoch, clumping diagnostics for the recorded
projection batches are printed directly into the Slurm `.out` log, including
the standard-deviation, largest-gap, and two-cluster columns described above.
Outputs are isolated under:

```text
logs/slow-svreg-quantile-q1p0_pipeline_<job-id>.out
logs/slow-svreg-quantile-q1p0_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-quantile-q1p0/
├── best.pt -> best_1.pt
├── best_1.pt ... best_8.pt
├── embeddings.npz
├── score.txt
└── wandb/
results/<job-id>-slow-svreg-quantile-q1p0/
└── projections.json
```

#### Guided Slow SVReg + quantile-shape ablation

This combines the guided direction selector with the same quantile-shape loss.
The quantile term is evaluated on the `K=1024` directions selected from `8192`
candidates by the guided method. Defaults otherwise match the controlled
29-epoch experiments: batch size `8`, window size `4`, latent dimension `128`,
gated residual predictor, and quantile coefficient `1`.

Run the complete training, best-checkpoint embedding, and scoring pipeline:

```bash
bash hpc/submit_slow_svreg_guided_quantile_pipeline.sh
```

The pipeline accepts `--max-hours N` for its Slurm wall-time request and
defaults to `24` hours.

The pipeline prints the per-epoch clumping diagnostics in its Slurm output and
saves raw projections. Outputs are isolated under:

```text
logs/guided-quantile-k1024-r8-q1p0_pipeline_<job-id>.out
checkpoints/<job-id>-guided-quantile-k1024-r8-q1p0/
├── best.pt -> best_1.pt
├── best_embeddings.npz
├── best_score.txt
└── wandb/
results/<job-id>-guided-quantile-k1024-r8-q1p0/
└── projections.json
```

#### Evaluate an existing checkpoint

Use this when training has already produced a checkpoint but did not reach the
embedding and scoring stages. For the original shared Slow SVReg run:

```bash
bash hpc/submit_checkpoint_evaluation.sh \
  --checkpoint "checkpoints/slow-svreg/best.pt"
```

For a newer job-isolated run, pass its actual checkpoint instead:

```bash
bash hpc/submit_checkpoint_evaluation.sh \
  --checkpoint "checkpoints/<job-id>-slow-svreg/best.pt"
```

This submits a separate A100 job. It derives output names from the supplied
checkpoint and creates the files beside it. For a checkpoint named `best.pt`,
the outputs are:

```text
logs/checkpoint_eval_<evaluation-job-id>.out
logs/checkpoint_eval_<evaluation-job-id>.err
<checkpoint-directory>/best_embedding.npz
<checkpoint-directory>/best_embedding_score.txt
```

`best_embedding_score.txt` contains both the test score table and the receipt.
The same command can evaluate `best_2.pt` through `best_8.pt`; for example,
`best_2.pt` produces `best_2_embedding.npz` and
`best_2_embedding_score.txt`.

#### Evaluate every checkpoint in one folder

Submit one GPU job that scores every top-level `.pt` file in a checkpoint
folder using the validation split:

```bash
bash hpc/submit_bulk_checkpoint_evaluation.sh \
  "checkpoints/<job-id>-guided-k1024-r8"
```

Only files matching `FOLDER/*.pt` are considered; nested directories are not
searched. The script prints the complete checkpoint list before submitting and
the job prints it again before evaluation. The DL Slurm account
`csci_ga_3033_025-2026fa` is used by default.

The bulk evaluator is validation-only and never accesses test scores. Use its
CSV for checkpoint selection, then run `score.py --test` once for the selected
checkpoint.

For every `x.pt`, the job creates:

```text
x_embedding_bulk.npz
x_score_bulk.txt
```

It continually updates the combined file:

```text
FOLDER/score_bulk.csv
```

The CSV contains checkpoint path, checkpoint filename, and the validation
alpha, zeta, and combined MSE for both the linear and kNN probes. Existing
`x_embedding_bulk.npz` files are reused without regeneration. Existing score
files are reused only when they explicitly contain `MSE on val`; legacy test
score files are overwritten with validation results. Pass `--overwrite` to
recompute everything, or change the wall time with `--max-hours N`.

Resource selection is automatic. When every checkpoint already has an
`x_embedding_bulk.npz`, the script submits a CPU-only job to `n2c48m24` and
requests no GPU. If at least one embedding is missing (or `--overwrite` is
passed), it requests an A100 and extracts only the missing embeddings before
validation scoring.

Monitor any submitted job with:

```bash
squeue -j <job-id>
sacct -j <job-id> --format=JobID,State,Elapsed,ExitCode
tail -f logs/<matching-log-name>_<job-id>.out
```

## Reference implementation

The baseline architecture and objective are behavior-preserving adaptations of
the public code accompanying *Representation Learning for Spatiotemporal
Physical Systems*:

https://github.com/helenqu/physical-representation-learning

Reference commit inspected during the initial implementation:
`bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.
