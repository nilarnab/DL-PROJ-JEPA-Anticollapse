#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_checkpoint_evaluation.sh --checkpoint PATH [options]

Submit a GPU job that extracts embeddings from a trained checkpoint and runs
score.py --test. Outputs are written beside the checkpoint.

Required:
  --checkpoint PATH   Training checkpoint to evaluate

Options:
  --data PATH         Active-matter dataset directory
                      (default: $THE_WELL_DATA_DIR/active_matter, or
                       <project>/data/active_matter)
  --workers N         Embedding dataloader workers (default: 12)
  -h, --help          Show this help

For a checkpoint named best.pt, this creates:
  best_embedding.npz
  best_embedding_score.txt
EOF
}

CHECKPOINT=""
WORKERS=12
PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DEFAULT_DATA_ROOT="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
DATA_DIR="$DEFAULT_DATA_ROOT/active_matter"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --checkpoint)
            [[ $# -ge 2 ]] || { echo "Missing value for --checkpoint" >&2; exit 2; }
            CHECKPOINT="$2"
            shift 2
            ;;
        --data)
            [[ $# -ge 2 ]] || { echo "Missing value for --data" >&2; exit 2; }
            DATA_DIR="$2"
            shift 2
            ;;
        --workers)
            [[ $# -ge 2 ]] || { echo "Missing value for --workers" >&2; exit 2; }
            WORKERS="$2"
            shift 2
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

[[ -n "$CHECKPOINT" ]] || { echo "--checkpoint is required" >&2; usage >&2; exit 2; }
[[ "$WORKERS" =~ ^[0-9]+$ ]] || { echo "--workers must be a non-negative integer" >&2; exit 2; }

if [[ "$CHECKPOINT" != /* ]]; then
    CHECKPOINT="$PROJECT_DIR/$CHECKPOINT"
fi
if [[ "$DATA_DIR" != /* ]]; then
    DATA_DIR="$PROJECT_DIR/$DATA_DIR"
fi

[[ -f "$CHECKPOINT" ]] || { echo "Checkpoint not found: $CHECKPOINT" >&2; exit 1; }
[[ -d "$DATA_DIR/data/train" ]] || {
    echo "Active-matter dataset not found under: $DATA_DIR" >&2
    exit 1
}

PYTHON="$PROJECT_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || {
    echo "Missing $PYTHON. Set up and activate the project environment first." >&2
    exit 1
}

CHECKPOINT_DIR=$(dirname "$CHECKPOINT")
CHECKPOINT_FILE=$(basename "$CHECKPOINT")
CHECKPOINT_STEM="${CHECKPOINT_FILE%.*}"
EMBEDDINGS="$CHECKPOINT_DIR/${CHECKPOINT_STEM}_embedding.npz"
SCORE_OUTPUT="$CHECKPOINT_DIR/${CHECKPOINT_STEM}_embedding_score.txt"

cd "$PROJECT_DIR"
mkdir -p logs

JOB_ID=$(clean_sbatch --parsable \
  --job-name=jepa-eval \
  --account=csci_ga_3033_025-2026fa \
  --partition=c12m85-a100-1 \
  --exclude=b-32-45,b-19-9,b-19-52 \
  --gres=gpu:a100:1 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=02:00:00 \
  --export=ALL \
  --no-requeue \
  --chdir="$PROJECT_DIR" \
  --output="logs/checkpoint_eval_%j.out" \
  --error="logs/checkpoint_eval_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    echo \"=== Extracting embeddings ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"$CHECKPOINT\" \\
      --data \"$DATA_DIR\" \\
      --output \"$EMBEDDINGS\" \\
      --device cuda \\
      --workers $WORKERS

    [[ -f \"$EMBEDDINGS\" ]] || { echo \"Missing embedding output: $EMBEDDINGS\" >&2; exit 1; }

    echo \"=== Scoring test embeddings ===\"
    \"$PYTHON\" score.py \\
      --test \\
      --data \"$DATA_DIR\" \\
      \"$EMBEDDINGS\" | tee \"$SCORE_OUTPUT\"

    echo \"=== Evaluation complete ===\"
    echo \"Checkpoint: $CHECKPOINT\"
    echo \"Embeddings: $EMBEDDINGS\"
    echo \"Score and receipt: $SCORE_OUTPUT\"
  ")

echo "Submitted checkpoint evaluation: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/checkpoint_eval_${JOB_ID}.out"
echo "Check status with: squeue -j $JOB_ID"
echo "Embeddings will be written to: $EMBEDDINGS"
echo "Score and receipt will be written to: $SCORE_OUTPUT"
