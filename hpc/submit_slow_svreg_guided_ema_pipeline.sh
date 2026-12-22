#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_guided_ema_pipeline.sh [options]

Options:
  --account NAME              Slurm account (default: csci_ga_3033_025-2026fa)
  --batch-size N              Samples per GPU batch (default: 8)
  --window-size N             Context and target frames; supported: 4 or 16 (default: 4)
  --epochs N                  Training epochs (default: 29)
  --max-hours N               Slurm wall-time limit in hours (default: 24)
  --ema-decay X               Target-encoder EMA decay in [0, 1) (default: 0.996)
  --num-slices N              Selected guided directions K (default: 1024)
  --candidate-multiplier N    Candidate-to-selected ratio (default: 8)
  --projection-log-batches N  Save first N projection batches/epoch (default: 0)
  -h, --help                  Show this help
EOF
}

SLURM_ACCOUNT=csci_ga_3033_025-2026fa
BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
EMA_DECAY=0.996
NUM_SLICES=1024
CANDIDATE_MULTIPLIER=8
PROJECTION_LOG_BATCHES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --account) SLURM_ACCOUNT="${2:?Missing value for --account}"; shift 2 ;;
        --batch-size) BATCH_SIZE="${2:?Missing value for --batch-size}"; shift 2 ;;
        --window-size) WINDOW_SIZE="${2:?Missing value for --window-size}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing value for --epochs}"; shift 2 ;;
        --max-hours) MAX_HOURS="${2:?Missing value for --max-hours}"; shift 2 ;;
        --ema-decay) EMA_DECAY="${2:?Missing value for --ema-decay}"; shift 2 ;;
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
(( CANDIDATE_MULTIPLIER >= 2 )) || {
    echo "--candidate-multiplier must be at least 2" >&2; exit 2;
}
nonnegative_integer "$PROJECTION_LOG_BATCHES" || {
    echo "--projection-log-batches must be nonnegative" >&2; exit 2;
}
[[ "$EMA_DECAY" =~ ^0([.][0-9]+)?$ ]] || {
    echo "--ema-decay must be in [0, 1), for example 0.996" >&2; exit 2;
}

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
EMA_TAG="${EMA_DECAY/./p}"
RUN_TAG="guided-ema-k${NUM_SLICES}-r${CANDIDATE_MULTIPLIER}-d${EMA_TAG}"

if (( EPOCHS >= 29 )); then
    CHECKPOINT_EPOCHS="[29]"
else
    CHECKPOINT_EPOCHS="[]"
fi

cd "$PROJECT_DIR"
mkdir -p logs
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON" >&2; exit 1; }
if ! "$PYTHON" -c "import wandb" >/dev/null 2>&1; then
    echo "Missing wandb. Run: python -m pip install -r requirements.txt" >&2; exit 1
fi
[[ -d "$DATA_DIR/active_matter/data/train" ]] || {
    echo "Missing active-matter dataset under $DATA_DIR/active_matter" >&2; exit 1;
}

JOB_ID=$(clean_sbatch --parsable \
  --job-name="g-ema-k${NUM_SLICES}-r${CANDIDATE_MULTIPLIER}" \
  --account="$SLURM_ACCOUNT" \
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
    CHECKPOINT=\"\$RUN_DIR/best.pt\"
    EMBEDDINGS=\"\$RUN_DIR/embeddings.npz\"
    SCORE_OUTPUT=\"\$RUN_DIR/score.txt\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"${RUN_TAG}-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"
    RESUME_ARGS=()
    if [[ -f \"\$CHECKPOINT\" ]]; then
      echo \"Resuming training from \$CHECKPOINT\"
      RESUME_ARGS=(--resume \"\$CHECKPOINT\")
    fi

    echo \"=== Training guided Slow SVReg + EMA teacher ===\"
    \"$PYTHON\" train_slow_svreg_guided_ema.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.results_suffix=${RUN_TAG} \\
      train.batch_size=${BATCH_SIZE} \\
      train.num_epochs=${EPOCHS} \\
      train.ema_decay=${EMA_DECAY} \\
      train.num_slices=${NUM_SLICES} \\
      train.svreg_candidate_multiplier=${CANDIDATE_MULTIPLIER} \\
      train.projection_log_batches=${PROJECTION_LOG_BATCHES} \\
      \"train.checkpoint_epochs=${CHECKPOINT_EPOCHS}\" \\
      dataset.num_frames=${WINDOW_SIZE}

    [[ -f \"\$CHECKPOINT\" ]] || {
      echo \"Training finished without creating \$CHECKPOINT\" >&2; exit 1;
    }
    echo \"=== Extracting EMA target-encoder embeddings ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"\$CHECKPOINT\" \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"\$EMBEDDINGS\" \\
      --device cuda \\
      --workers 12
    echo \"=== Scoring test embeddings ===\"
    \"$PYTHON\" score.py --test --data \"$DATA_DIR/active_matter\" \\
      \"\$EMBEDDINGS\" | tee \"\$SCORE_OUTPUT\"
    echo \"=== Pipeline complete ===\"
    echo \"Best checkpoint: \$CHECKPOINT\"
    echo \"EMA embeddings: \$EMBEDDINGS\"
    echo \"Score receipt: \$SCORE_OUTPUT\"
  ")

RUN_DIR="$PROJECT_DIR/checkpoints/${JOB_ID}-${RUN_TAG}"
echo "Submitted guided Slow SVReg + EMA pipeline: $JOB_ID"
echo "Configuration: account=$SLURM_ACCOUNT, K=$NUM_SLICES, ratio=$CANDIDATE_MULTIPLIER, EMA=$EMA_DECAY, batch=$BATCH_SIZE, epochs=$EPOCHS, max hours=$MAX_HOURS"
echo "Follow: tail -f $PROJECT_DIR/logs/${RUN_TAG}_pipeline_${JOB_ID}.out"
echo "Best checkpoint: $RUN_DIR/best.pt"
echo "Score: $RUN_DIR/score.txt"
if (( PROJECTION_LOG_BATCHES > 0 )); then
    echo "Projection diagnostics: $PROJECT_DIR/results/${JOB_ID}-${RUN_TAG}/projections.json"
fi
