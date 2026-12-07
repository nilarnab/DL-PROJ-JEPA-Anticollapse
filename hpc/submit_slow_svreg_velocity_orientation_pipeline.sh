#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_velocity_orientation_pipeline.sh [options]

Options:
  --batch-size N    Samples per GPU batch (default: 8)
  --window-size N   Context frames; supported: 4 or 16 (default: 4)
  --epochs N        Number of training epochs (default: 29)
  -h, --help        Show this help
EOF
}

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

JOB_ID=$(clean_sbatch --parsable \
  --job-name=vo-svreg-all \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=24:00:00 \
  --export=ALL \
  --no-requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/vo_slow_svreg_pipeline_%j.out" \
  --error="logs/vo_slow_svreg_pipeline_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"
    RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-velocity-orientation\"
    RUN_DIR=\"$PROJECT_DIR/checkpoints/\$RUN_NAME\"
    CHECKPOINT=\"\$RUN_DIR/best.pt\"
    EMBEDDINGS=\"\$RUN_DIR/embeddings.npz\"
    SCORE_OUTPUT=\"\$RUN_DIR/score.txt\"
    RESULTS_DIR=\"$PROJECT_DIR/results/\$RUN_NAME\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"vo-slow-svreg-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\" \"\$RESULTS_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    RESUME_ARGS=()
    if [[ -f \"\$CHECKPOINT\" ]]; then
      RESUME_ARGS=(--resume \"\$CHECKPOINT\")
    fi
    echo \"=== Training velocity+orientation Slow SVReg ===\"
    \"$PYTHON\" train_slow_svreg_velocity_orientation.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.batch_size=$BATCH_SIZE \\
      train.num_epochs=$EPOCHS \\
      dataset.num_frames=$WINDOW_SIZE

    [[ -f \"\$CHECKPOINT\" ]] || { echo \"Missing \$CHECKPOINT\" >&2; exit 1; }
    echo \"=== Extracting embeddings ===\"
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
    echo \"Score and receipt: \$SCORE_OUTPUT\"
    echo \"Projection diagnostics: \$RESULTS_DIR/projections.json\"
  ")

echo "Submitted velocity+orientation Slow SVReg pipeline: $JOB_ID"
echo "Batch size: $BATCH_SIZE"
echo "Window size: $WINDOW_SIZE context frames + $WINDOW_SIZE target frames"
echo "Epochs: $EPOCHS"
echo "Follow: tail -f $PROJECT_DIR/logs/vo_slow_svreg_pipeline_${JOB_ID}.out"
echo "Check status: squeue -j $JOB_ID"
echo "Best checkpoint: $PROJECT_DIR/checkpoints/${JOB_ID}-slow-svreg-velocity-orientation/best.pt"
echo "Results: $PROJECT_DIR/results/${JOB_ID}-slow-svreg-velocity-orientation/projections.json"
