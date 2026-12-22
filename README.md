# Active-Matter JEPA Anti-Collapse

## Project overview

This repository studies anti-collapse regularization for a convolutional
Joint-Embedding Predictive Architecture (JEPA) trained on the Active Matter
dataset. The encoder learns from four context frames and predicts the latent
representation of the following four frames. Frozen 128-dimensional embeddings
are evaluated by predicting the physical parameters $\alpha$ and $\zeta$ with
the course-provided linear and k-nearest-neighbor regressors.

The reproducible experiments retained here are:

1. **Slow SVReg**, the main baseline.
2. **Greedy Low-Variance Direction Sampling**, which samples a larger candidate
   set and applies SVReg to the directions with the lowest variance in a latent
   memory bank.
3. **Anti-Cluster Regularization**, which adds a Gaussian quantile-shape loss
   to discourage projected representations from separating into a few piles.

Reusable encoders, predictors, objectives, data loading, training, and
evaluation components live under `src/`. The root training files assemble
those components for each experiment.

## Setup

On NYU Open OnDemand, open a CPU session and enter the repository:

```bash
cd "/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
mkdir -p logs checkpoints results
```

If `uv` is unavailable, install it in the user environment:

```bash
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
```

Create the Python 3.11 environment, install dependencies, and run the tests:

```bash
export PROJECT_DIR="$PWD"
bash hpc/setup_cpu.sh
source .venv/bin/activate
python -m pytest -q
```

Slow SVReg training logs metrics to Weights & Biases. Authenticate once before
submitting a training job:

```bash
wandb login
```

All commands below assume:

```bash
export PROJECT_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
export THE_WELL_DATA_DIR="$PROJECT_DIR/data"
cd "$PROJECT_DIR"
```

## Dataset download

Download the exact Active Matter dataset specified by the project:

```bash
export HF_HOME="/scratch/$USER/.cache/huggingface"
mkdir -p "$THE_WELL_DATA_DIR/active_matter"

.venv/bin/hf download polymathic-ai/active_matter \
  --repo-type dataset \
  --local-dir "$THE_WELL_DATA_DIR/active_matter"
```

Verify that every official split contains HDF5 files:

```bash
bash -c 'set -euo pipefail
ROOT="/scratch/$USER/DL-PROJ-JEPA-Anticollapse/data/active_matter/data"
for SPLIT in train valid test; do
  DIR="$ROOT/$SPLIT"
  [[ -d "$DIR" ]] || { echo "Missing $DIR" >&2; exit 1; }
  find "$DIR" -type f \( -name "*.h5" -o -name "*.hdf5" \) \
    -print -quit | grep -q . || {
      echo "No HDF5 files in $DIR" >&2
      exit 1
    }
done
echo "ALL GOOD: active_matter splits are present"
find "$ROOT" -type f \( -name "*.h5" -o -name "*.hdf5" \) | wc -l
'
```

## Ordinary Slow SVReg baseline

The baseline uses the convolutional encoder, gated residual predictor, pooled
Slow SVReg, batch size 8, four context and four target frames, latent dimension
128, and 1,024 random projection directions.

Submit the complete 29-epoch baseline:

```bash
bash hpc/submit_slow_svreg_pipeline.sh
```

Change the main training settings when needed:

```bash
bash hpc/submit_slow_svreg_pipeline.sh \
  --batch-size 8 \
  --window-size 4 \
  --epochs 100
```

The job writes isolated outputs using its Slurm job ID:

```text
logs/slow_svreg_pipeline_<job-id>.out
logs/slow_svreg_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg/
results/<job-id>-slow-svreg/projections.json
```

The checkpoint directory contains the ranked validation checkpoints,
embeddings, scorer output, and local W&B files. The pipeline resumes from
`best.pt` if the same requeued Slurm job starts again.

## Greedy Low-Variance Direction Sampling

The greedy method keeps the Slow SVReg architecture and loss coefficients. By
default it samples 8,192 candidate directions, evaluates them using a bank of
256 latent vectors, and retains the 1,024 lowest-variance directions for the
differentiable SVReg loss.

Run the reported default configuration:

```bash
bash hpc/submit_slow_svreg_guided_sample_pipeline.sh
```

Run the longer configuration used for the final comparison:

```bash
bash hpc/submit_slow_svreg_guided_sample_pipeline.sh \
  --epochs 100 \
  --max-hours 48 \
  --num-slices 1024 \
  --candidate-multiplier 8
```

The principal outputs are:

```text
logs/guided-k1024-r8_pipeline_<job-id>.out
logs/guided-k1024-r8_pipeline_<job-id>.err
checkpoints/<job-id>-guided-k1024-r8/
```

Projection logging is disabled by default. Enable it for the first `N` batches
of every epoch with `--projection-log-batches N`.

## Anti-Cluster Regularization

The anti-cluster method adds a quantile-shape loss to ordinary Slow SVReg. For
each random projection direction, it centers and standardizes the batch,
sorts the projected values, and compares them with fixed standard-normal
quantiles. The reported coefficient is 1.0.

Run the reported 29-epoch configuration:

```bash
bash hpc/submit_slow_svreg_quantile_pipeline.sh
```

Run the longer configuration used for the final model:

```bash
bash hpc/submit_slow_svreg_quantile_pipeline.sh \
  --epochs 100 \
  --max-hours 48 \
  --quantile-coeff 1.0
```

The principal outputs are:

```text
logs/slow-svreg-quantile-q1p0_pipeline_<job-id>.out
logs/slow-svreg-quantile-q1p0_pipeline_<job-id>.err
checkpoints/<job-id>-slow-svreg-quantile-q1p0/
results/<job-id>-slow-svreg-quantile-q1p0/projections.json
```

## Embedding extraction and validation scoring

Model selection must use the validation split. To evaluate every top-level
checkpoint in one run directory, submit:

```bash
bash hpc/submit_bulk_checkpoint_evaluation.sh \
  "checkpoints/<job-id>-slow-svreg-quantile-q1p0"
```

Use the corresponding greedy or baseline checkpoint directory when evaluating
those methods. The evaluator:

- considers only `FOLDER/*.pt` and ignores nested directories;
- extracts only missing embeddings;
- reuses existing embeddings when possible;
- invokes `score.py` without `--test`;
- writes one validation score file per checkpoint; and
- continually updates `FOLDER/score_bulk.csv`.

If every embedding already exists, the job runs on CPU. Otherwise it requests
an A100 for the missing embedding extraction. Use the resulting validation CSV
for checkpoint and hyperparameter selection.

To extract a single checkpoint manually:

```bash
.venv/bin/python -m src.evaluation.extract_embeddings \
  "checkpoints/<run>/best.pt" \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  --output "checkpoints/<run>/best_embedding.npz" \
  --device cuda \
  --workers 12
```

Score that embedding on validation by omitting `--test`:

```bash
.venv/bin/python score.py \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  "checkpoints/<run>/best_embedding.npz"
```

## Final test scoring

Use the test split only after the method, hyperparameters, and checkpoint have
been selected from validation results. Given the final `.npz` file, run:

```bash
.venv/bin/python score.py \
  --test \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  "checkpoints/<selected-run>/<selected-embedding>.npz"
```

The final line beginning with `receipt` is tied to that exact embedding file
and `score.py` version. Save both the `.npz` file and receipt output.

### Score the submitted Keel Crew embeddings

The repository includes the final `keel_crew.npz` embedding file. From the
project root, reproduce its test score and receipt with:

```bash
.venv/bin/python score.py \
  --test \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  keel_crew.npz
```

If only the selected checkpoint exists, the following GPU submission extracts
its embeddings and performs the final test evaluation:

```bash
bash hpc/submit_checkpoint_evaluation.sh \
  --checkpoint "checkpoints/<selected-run>/<selected-checkpoint>.pt"
```

## Code and Artifacts

The saved artifacts for our final Anti-Clustering model are available in
[anti_cluster_epoch78](./anti_cluster_epoch78/), or as a
[ZIP download](./keel_crew_epoch78.zip).

The model was trained for 100 epochs. Epoch 78 was selected using the
lowest average of linear and kNN validation mean MSEs among the 17
evaluated checkpoints.

| Artifact | File |
| --- | --- |
| Saved backbone and predictor weights | [epoch-0078.pt](./anti_cluster_epoch78/epoch-0078.pt) |
| Resolved training configuration | [resolved_config.yaml](./anti_cluster_epoch78/resolved_config.yaml) |
| Training log | [train.log](./anti_cluster_epoch78/train.log) |
| Validation results used for checkpoint selection | [validation_scores.csv](./anti_cluster_epoch78/validation_scores.csv) |
| Final test results and receipt | [test_scores.txt](./anti_cluster_epoch78/test_scores.txt) |

The checkpoint is compatible with the repository's existing embedding
extraction and evaluation scripts. It contains the trained encoder and
predictor weights and configuration; optimizer and scheduler states
are omitted.

Criterion implementations, training code, and evaluation scripts are
provided elsewhere in this repository, as described above. Environment
instructions and dependencies are documented in [ENV.md](./ENV.md)
and [requirements.txt](./requirements.txt).

## Projection-clumping analysis

Projection JSON files contain values immediately before SVReg computes their
standard deviations. Analyze one with:

```bash
.venv/bin/python -m src.evaluation.analyze_projection_clumping \
  "results/<run>/projections.json" \
  --output "results/<run>-projection-clumping.csv"
```

The output includes mean and median projected standard deviation, the
percentage of directions below the SVReg floor, the normalized largest-gap
score, and the best two-cluster improvement. The `std>=1` columns identify
directions that satisfy SVReg's variance constraint but still appear clumped.

## Reference implementation

The baseline architecture and objective are behavior-preserving adaptations of
the public implementation accompanying *Representation Learning for
Spatiotemporal Physical Systems*:

https://github.com/helenqu/physical-representation-learning

Reference commit used during the initial implementation:
`bb77f7b5b506ba793ca7e746e1d0e3c12f70c0db`.
