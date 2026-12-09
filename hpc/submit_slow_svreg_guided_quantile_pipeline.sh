#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_guided_quantile_pipeline.sh [options]

Options:
  --batch-size N       Samples per GPU batch (default: 8)
  --window-size N      Context and target frames; supported: 4 or 16 (default: 4)
  --epochs N           Training epochs (default: 29)
  --max-hours N        Slurm wall-time limit in hours (default: 24)
  --quantile-coeff X   Quantile-shape loss coefficient (default: 1.0)
  -h, --help           Show this help
EOF
}

BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
QUANTILE_COEFF=1.0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-size) BATCH_SIZE="${2:?Missing value for --batch-size}"; shift 2 ;;
        --window-size) WINDOW_SIZE="${2:?Missing value for --window-size}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing value for --epochs}"; shift 2 ;;
        --max-hours) MAX_HOURS="${2:?Missing value for --max-hours}"; shift 2 ;;
        --quantile-coeff)
            QUANTILE_COEFF="${2:?Missing value for --quantile-coeff}"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || {
    echo "--batch-size must be a positive integer" >&2; exit 2;
}
[[ "$WINDOW_SIZE" == "4" || "$WINDOW_SIZE" == "16" ]] || {
    echo "--window-size must be 4 or 16" >&2; exit 2;
}
[[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || {
    echo "--epochs must be a positive integer" >&2; exit 2;
}
[[ "$MAX_HOURS" =~ ^[1-9][0-9]*$ ]] || {
    echo "--max-hours must be a positive integer" >&2; exit 2;
}
[[ "$QUANTILE_COEFF" =~ ^[0-9]+([.][0-9]+)?$ ]] || {
    echo "--quantile-coeff must be a nonnegative number" >&2; exit 2;
}

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
COEFF_TAG="${QUANTILE_COEFF//./p}"
RUN_TAG="guided-quantile-k1024-r8-q${COEFF_TAG}"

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
  --job-name=guided-quantile \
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
    CHECKPOINT=\"\$RUN_DIR/best.pt\"
    EMBEDDINGS=\"\$RUN_DIR/best_embeddings.npz\"
    SCORE_OUTPUT=\"\$RUN_DIR/best_score.txt\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"${RUN_TAG}-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    RESUME_ARGS=()
    if [[ -f \"\$CHECKPOINT\" ]]; then
      echo \"Resuming training from \$CHECKPOINT\"
      RESUME_ARGS=(--resume \"\$CHECKPOINT\")
    fi

    echo \"=== Training guided Slow SVReg + quantile loss (K=1024, ratio=8) ===\"
    \"$PYTHON\" train_slow_svreg_guided_quantile.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.results_suffix=${RUN_TAG} \\
      train.batch_size=${BATCH_SIZE} \\
      train.num_epochs=${EPOCHS} \\
      train.num_slices=1024 \\
      train.svreg_candidate_multiplier=8 \\
      train.quantile_coeff=${QUANTILE_COEFF} \\
      train.projection_log_batches=32 \\
      train.projection_log_statistics=true \\
      dataset.num_frames=${WINDOW_SIZE}

    [[ -f \"\$CHECKPOINT\" ]] || {
      echo \"Training finished without creating \$CHECKPOINT\" >&2; exit 1;
    }

    echo \"=== Extracting embeddings from best validation checkpoint ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"\$CHECKPOINT\" \\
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
    echo \"Best checkpoint: \$CHECKPOINT\"
    echo \"Embeddings: \$EMBEDDINGS\"
    echo \"Score receipt: \$SCORE_OUTPUT\"
  ")

RUN_DIR="$PROJECT_DIR/checkpoints/${JOB_ID}-${RUN_TAG}"
echo "Submitted guided Slow SVReg + quantile pipeline: $JOB_ID"
echo "Configuration: K=1024, ratio=8, batch=$BATCH_SIZE, window=$WINDOW_SIZE, epochs=$EPOCHS, max hours=$MAX_HOURS, quantile=$QUANTILE_COEFF"
echo "Follow: tail -f $PROJECT_DIR/logs/${RUN_TAG}_pipeline_${JOB_ID}.out"
echo "Best checkpoint: $RUN_DIR/best.pt"
echo "Score: $RUN_DIR/best_score.txt"
echo "Projection diagnostics: $PROJECT_DIR/results/${JOB_ID}-${RUN_TAG}/projections.json"
