#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_guided_sample_pipeline.sh [options]

Options:
  --batch-size N              Samples per GPU batch (default: 8)
  --window-size N             Context and target frames; supported: 4 or 16 (default: 4)
  --epochs N                  Training epochs (default: 29)
  --max-hours N               Slurm wall-time limit in hours (default: 24)
  --num-slices N              Selected SVReg directions K (default: 1024)
  --candidate-multiplier N    Candidate-to-selected ratio (default: 8)
  --projection-log-batches N  Save projections for first N batches/epoch (default: 0)
  -h, --help                  Show this help
EOF
}

BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
NUM_SLICES=1024
CANDIDATE_MULTIPLIER=8
PROJECTION_LOG_BATCHES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-size) BATCH_SIZE="${2:?Missing value for --batch-size}"; shift 2 ;;
        --window-size) WINDOW_SIZE="${2:?Missing value for --window-size}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing value for --epochs}"; shift 2 ;;
        --max-hours) MAX_HOURS="${2:?Missing value for --max-hours}"; shift 2 ;;
        --num-slices) NUM_SLICES="${2:?Missing value for --num-slices}"; shift 2 ;;
        --candidate-multiplier)
            CANDIDATE_MULTIPLIER="${2:?Missing value for --candidate-multiplier}"
            shift 2
            ;;
        --projection-log-batches)
            PROJECTION_LOG_BATCHES="${2:?Missing value for --projection-log-batches}"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

positive_integer() { [[ "$1" =~ ^[1-9][0-9]*$ ]]; }
nonnegative_integer() { [[ "$1" =~ ^[0-9]+$ ]]; }

positive_integer "$BATCH_SIZE" || { echo "--batch-size must be positive" >&2; exit 2; }
[[ "$WINDOW_SIZE" == "4" || "$WINDOW_SIZE" == "16" ]] || {
    echo "--window-size must be 4 or 16" >&2; exit 2;
}
positive_integer "$EPOCHS" || { echo "--epochs must be positive" >&2; exit 2; }
positive_integer "$MAX_HOURS" || { echo "--max-hours must be positive" >&2; exit 2; }
positive_integer "$NUM_SLICES" || { echo "--num-slices must be positive" >&2; exit 2; }
positive_integer "$CANDIDATE_MULTIPLIER" || {
    echo "--candidate-multiplier must be positive" >&2; exit 2;
}
if (( CANDIDATE_MULTIPLIER < 2 )); then
    echo "--candidate-multiplier must be at least 2 for guided selection" >&2
    exit 2
fi
nonnegative_integer "$PROJECTION_LOG_BATCHES" || {
    echo "--projection-log-batches must be nonnegative" >&2; exit 2;
}

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
RUN_TAG="guided-k${NUM_SLICES}-r${CANDIDATE_MULTIPLIER}"
EVALUATION_STEM="best"

if (( EPOCHS >= 29 )); then
    CHECKPOINT_EPOCHS="[29]"
else
    CHECKPOINT_EPOCHS="[]"
fi

cd "$PROJECT_DIR"
mkdir -p logs
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON" >&2; exit 1; }
if ! "$PYTHON" -c "import wandb" >/dev/null 2>&1; then
    echo "Missing wandb. Run: python -m pip install -r requirements.txt" >&2
    exit 1
fi
[[ -d "$DATA_DIR/active_matter/data/train" ]] || {
    echo "Missing active-matter dataset under $DATA_DIR/active_matter" >&2; exit 1;
}

JOB_ID=$(clean_sbatch --parsable \
  --job-name="g-k${NUM_SLICES}-r${CANDIDATE_MULTIPLIER}" \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time="${MAX_HOURS}:00:00" \
  --export=ALL \
  --requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/${RUN_TAG}_pipeline_%j.out" \
  --error="logs/${RUN_TAG}_pipeline_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"
    RUN_NAME=\"\${SLURM_JOB_ID}-${RUN_TAG}\"
    RUN_DIR=\"$PROJECT_DIR/checkpoints/\$RUN_NAME\"
    EVALUATION_CHECKPOINT=\"\$RUN_DIR/${EVALUATION_STEM}.pt\"
    EMBEDDINGS=\"\$RUN_DIR/${EVALUATION_STEM}_embeddings.npz\"
    SCORE_OUTPUT=\"\$RUN_DIR/${EVALUATION_STEM}_score.txt\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"${RUN_TAG}-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    RESUME_ARGS=()
    if [[ -f \"\$RUN_DIR/best.pt\" ]]; then
      echo \"Resuming training from \$RUN_DIR/best.pt\"
      RESUME_ARGS=(--resume \"\$RUN_DIR/best.pt\")
    fi

    echo \"=== Training guided Slow SVReg: K=${NUM_SLICES}, ratio=${CANDIDATE_MULTIPLIER} ===\"
    \"$PYTHON\" train_slow_svreg_guided_sample.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.results_suffix=${RUN_TAG} \\
      train.batch_size=${BATCH_SIZE} \\
      train.num_epochs=${EPOCHS} \\
      train.num_slices=${NUM_SLICES} \\
      train.svreg_candidate_multiplier=${CANDIDATE_MULTIPLIER} \\
      train.projection_log_batches=${PROJECTION_LOG_BATCHES} \\
      \"train.checkpoint_epochs=${CHECKPOINT_EPOCHS}\" \\
      dataset.num_frames=${WINDOW_SIZE}

    if [[ ! -f \"\$EVALUATION_CHECKPOINT\" ]]; then
      echo \"Training finished without creating \$EVALUATION_CHECKPOINT\" >&2
      exit 1
    fi

    echo \"=== Extracting embeddings from best validation checkpoint ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"\$EVALUATION_CHECKPOINT\" \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"\$EMBEDDINGS\" \\
      --device cuda \\
      --workers 12

    echo \"=== Scoring test embeddings ===\"
    \"$PYTHON\" score.py \\
      --test \\
      --data \"$DATA_DIR/active_matter\" \\
      \"\$EMBEDDINGS\" | tee \"\$SCORE_OUTPUT\"

    echo \"=== Pipeline complete ===\"
    echo \"Evaluation checkpoint: \$EVALUATION_CHECKPOINT\"
    echo \"Embeddings: \$EMBEDDINGS\"
    echo \"Score receipt: \$SCORE_OUTPUT\"
  ")

RUN_DIR="$PROJECT_DIR/checkpoints/${JOB_ID}-${RUN_TAG}"
echo "Submitted guided Slow SVReg pipeline: $JOB_ID"
echo "Configuration: K=$NUM_SLICES, candidate ratio=$CANDIDATE_MULTIPLIER, epochs=$EPOCHS, max hours=$MAX_HOURS"
echo "Follow: tail -f $PROJECT_DIR/logs/${RUN_TAG}_pipeline_${JOB_ID}.out"
echo "Evaluation checkpoint: $RUN_DIR/${EVALUATION_STEM}.pt"
echo "Score: $RUN_DIR/${EVALUATION_STEM}_score.txt"
if (( PROJECTION_LOG_BATCHES > 0 )); then
    echo "Projection diagnostics: $PROJECT_DIR/results/${JOB_ID}-${RUN_TAG}/projections.json"
fi
