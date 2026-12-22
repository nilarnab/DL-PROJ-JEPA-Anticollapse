#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_velocity_orientation.sh [full|smoke] [options]

Options:
  --batch-size N    Samples per GPU batch (default: 8)
  --window-size N   Context frames; supported: 4 or 16 (default: 4)
  --epochs N        Number of full-training epochs (default: 29)
  -h, --help        Show this help
EOF
}

MODE=full
if [[ "${1:-}" == "full" || "${1:-}" == "smoke" ]]; then
    MODE="$1"
    shift
fi
BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-size) BATCH_SIZE="${2:?Missing value for --batch-size}"; shift 2 ;;
        --window-size) WINDOW_SIZE="${2:?Missing value for --window-size}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing value for --epochs}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid batch size" >&2; exit 2; }
[[ "$WINDOW_SIZE" == "4" || "$WINDOW_SIZE" == "16" ]] || {
    echo "--window-size must be 4 or 16" >&2; exit 2;
}
[[ "$EPOCHS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid epoch count" >&2; exit 2; }

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

cd "$PROJECT_DIR"
mkdir -p logs
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON" >&2; exit 1; }
"$PYTHON" -c "import wandb" >/dev/null 2>&1 || {
    echo "Missing wandb. Run: python -m pip install -r requirements.txt" >&2; exit 1;
}
[[ -d "$DATA_DIR/active_matter/data/train" ]] || {
    echo "Missing active-matter dataset under $DATA_DIR/active_matter" >&2; exit 1;
}

if [[ "$MODE" == "smoke" ]]; then
    JOB_NAME="vo-svreg-smoke"
    TIME_LIMIT="00:30:00"
    RUN_EPOCHS=1
else
    JOB_NAME="vo-svreg"
    TIME_LIMIT="24:00:00"
    RUN_EPOCHS="$EPOCHS"
fi

JOB_ID=$(sbatch --parsable \
  --job-name="$JOB_NAME" \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time="$TIME_LIMIT" \
  --requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/vo_slow_svreg_%j.out" \
  --error="logs/vo_slow_svreg_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"
    if [[ \"$MODE\" == \"smoke\" ]]; then
      RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-velocity-orientation-smoke\"
    else
      RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-velocity-orientation\"
    fi
    RUN_DIR=\"$PROJECT_DIR/checkpoints/\$RUN_NAME\"
    CHECKPOINT=\"\$RUN_DIR/best.pt\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"vo-slow-svreg-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    EXTRA_ARGS=()
    if [[ \"$MODE\" == \"smoke\" ]]; then
      EXTRA_ARGS=(train.max_steps=10 train.max_val_steps=3 train.target_global_batch_size=$BATCH_SIZE)
    elif [[ -f \"\$CHECKPOINT\" ]]; then
      EXTRA_ARGS=(--resume \"\$CHECKPOINT\")
    fi

    \"$PYTHON\" train_slow_svreg_velocity_orientation.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${EXTRA_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.batch_size=$BATCH_SIZE \\
      train.num_epochs=$RUN_EPOCHS \\
      dataset.num_frames=$WINDOW_SIZE
  ")

echo "Submitted $MODE velocity+orientation Slow SVReg job: $JOB_ID"
echo "Batch size: $BATCH_SIZE"
echo "Window size: $WINDOW_SIZE context frames + $WINDOW_SIZE target frames"
echo "Epochs: $RUN_EPOCHS"
echo "Follow: tail -f $PROJECT_DIR/logs/vo_slow_svreg_${JOB_ID}.out"
echo "Checkpoints: $PROJECT_DIR/checkpoints/${JOB_ID}-slow-svreg-velocity-orientation"
echo "Results: $PROJECT_DIR/results/${JOB_ID}-slow-svreg-velocity-orientation/projections.json"
