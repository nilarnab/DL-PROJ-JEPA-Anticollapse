#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_slow_svreg_pipeline_numslice_8times.sh [options]

Options:
  --batch-size N    Samples per GPU batch (default: 8)
  --window-size N   Consecutive context frames; supported: 4 or 16 (default: 4)
  --epochs N        Number of training epochs (default: 29)
  --max-hours N     Slurm wall-time limit in hours (default: 24)
  --log-projections Save the first 4 batches of projections per epoch
                    (default: disabled)
  -h, --help        Show this help
EOF
}

BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
PROJECTION_LOG_BATCHES=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --batch-size)
            [[ $# -ge 2 ]] || { echo "Missing value for --batch-size" >&2; exit 2; }
            BATCH_SIZE="$2"
            shift 2
            ;;
        --window-size)
            [[ $# -ge 2 ]] || { echo "Missing value for --window-size" >&2; exit 2; }
            WINDOW_SIZE="$2"
            shift 2
            ;;
        --epochs)
            [[ $# -ge 2 ]] || { echo "Missing value for --epochs" >&2; exit 2; }
            EPOCHS="$2"
            shift 2
            ;;
        --max-hours)
            [[ $# -ge 2 ]] || { echo "Missing value for --max-hours" >&2; exit 2; }
            MAX_HOURS="$2"
            shift 2
            ;;
        --log-projections)
            PROJECTION_LOG_BATCHES=4
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "--batch-size must be a positive integer" >&2
    exit 2
fi
if [[ "$WINDOW_SIZE" != "4" && "$WINDOW_SIZE" != "16" ]]; then
    echo "--window-size must be 4 or 16" >&2
    exit 2
fi
if [[ ! "$EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--epochs must be a positive integer" >&2
    exit 2
fi
if [[ ! "$MAX_HOURS" =~ ^[1-9][0-9]*$ ]]; then
    echo "--max-hours must be a positive integer" >&2
    exit 2
fi

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

cd "$PROJECT_DIR"
mkdir -p logs
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing $PYTHON. Run hpc/setup_cpu.sh from the OOD CPU session first." >&2
    exit 1
fi
if ! "$PYTHON" -c "import wandb" >/dev/null 2>&1; then
    echo "Missing wandb. Activate the environment and run:" >&2
    echo "  python -m pip install -r requirements.txt" >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR/active_matter/data/train" ]]; then
    echo "Missing active-matter dataset under $DATA_DIR/active_matter" >&2
    exit 1
fi

JOB_ID=$(clean_sbatch --parsable \
  --job-name=svreg-8192-all \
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
  --output="logs/slow_svreg_8192_pipeline_%j.out" \
  --error="logs/slow_svreg_8192_pipeline_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"
    RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-8192\"
    RUN_DIR=\"$PROJECT_DIR/checkpoints/\$RUN_NAME\"
    CHECKPOINT=\"\$RUN_DIR/best.pt\"
    EMBEDDINGS=\"\$RUN_DIR/embeddings.npz\"
    SCORE_OUTPUT=\"\$RUN_DIR/score.txt\"
    RESULTS_DIR=\"$PROJECT_DIR/results/\$RUN_NAME\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"slow-svreg-8192-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\" \"\$RESULTS_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    RESUME_ARGS=()
    if [[ -f \"\$CHECKPOINT\" ]]; then
      echo \"Resuming training from \$CHECKPOINT\"
      RESUME_ARGS=(--resume \"\$CHECKPOINT\")
    fi

    echo \"=== Training Slow SVReg with 8192 random directions ===\"
    \"$PYTHON\" train_slow_svreg.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\" \\
      train.run_name=\"\$RUN_NAME\" \\
      train.results_suffix=slow-svreg-8192 \\
      train.batch_size=$BATCH_SIZE \\
      train.num_slices=8192 \\
      train.num_epochs=$EPOCHS \\
      train.projection_log_batches=$PROJECTION_LOG_BATCHES \\
      dataset.num_frames=$WINDOW_SIZE

    if [[ ! -f \"\$CHECKPOINT\" ]]; then
      echo \"Training finished without creating \$CHECKPOINT\" >&2
      exit 1
    fi

    echo \"=== Extracting embeddings from best checkpoint ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"\$CHECKPOINT\" \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"\$EMBEDDINGS\" \\
      --device cuda \\
      --workers 12

    if [[ ! -f \"\$EMBEDDINGS\" ]]; then
      echo \"Embedding extraction finished without creating \$EMBEDDINGS\" >&2
      exit 1
    fi

    echo \"=== Scoring test embeddings ===\"
    \"$PYTHON\" score.py \\
      --test \\
      --data \"$DATA_DIR/active_matter\" \\
      \"\$EMBEDDINGS\" | tee \"\$SCORE_OUTPUT\"

    echo \"=== Pipeline complete ===\"
    echo \"Best checkpoint: \$CHECKPOINT\"
    echo \"Embeddings: \$EMBEDDINGS\"
    echo \"Score receipt: \$SCORE_OUTPUT\"
    if [[ $PROJECTION_LOG_BATCHES -gt 0 ]]; then
      echo \"Projection diagnostics: \$RESULTS_DIR/projections.json\"
    else
      echo \"Projection diagnostics: disabled\"
    fi
  ")

echo "Submitted 8192-direction Slow SVReg pipeline: $JOB_ID"
echo "Batch size: $BATCH_SIZE"
echo "Window size: $WINDOW_SIZE context frames + $WINDOW_SIZE target frames"
echo "Epochs: $EPOCHS"
echo "Max hours: $MAX_HOURS"
echo "Projection logging batches per epoch: $PROJECTION_LOG_BATCHES"
echo "Follow it with: tail -f $PROJECT_DIR/logs/slow_svreg_8192_pipeline_${JOB_ID}.out"
echo "Check status with: squeue -j $JOB_ID"
echo "Best checkpoint: $PROJECT_DIR/checkpoints/${JOB_ID}-slow-svreg-8192/best.pt"
if [[ "$PROJECTION_LOG_BATCHES" -gt 0 ]]; then
  echo "Results: $PROJECT_DIR/results/${JOB_ID}-slow-svreg-8192/projections.json"
else
  echo "Projection diagnostics: disabled"
fi
