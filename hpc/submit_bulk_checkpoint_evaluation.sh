#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_bulk_checkpoint_evaluation.sh FOLDER [options]

Scores every top-level FOLDER/*.pt checkpoint. Nested directories are ignored.

Options:
  --account NAME   Slurm account (default: csci_ga_3033_025-2026fa)
  --data PATH      Active-matter folder (default: <project>/data/active_matter)
  --workers N      Embedding dataloader workers (default: 12)
  --max-hours N    Slurm wall-time limit in hours (default: 48)
  --overwrite      Recompute existing embeddings and scores
  -h, --help       Show this help

For each x.pt, this creates x_embedding_bulk.npz and x_score_bulk.txt.
The combined table is written to FOLDER/score_bulk.csv.
EOF
}

[[ $# -gt 0 ]] || { usage >&2; exit 2; }
if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    usage
    exit 0
fi

FOLDER="$1"
shift
SLURM_ACCOUNT=csci_ga_3033_025-2026fa
WORKERS=12
MAX_HOURS=48
OVERWRITE_FLAG=""
PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}/active_matter"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --account) SLURM_ACCOUNT="${2:?Missing value for --account}"; shift 2 ;;
        --data) DATA_DIR="${2:?Missing value for --data}"; shift 2 ;;
        --workers) WORKERS="${2:?Missing value for --workers}"; shift 2 ;;
        --max-hours) MAX_HOURS="${2:?Missing value for --max-hours}"; shift 2 ;;
        --overwrite) OVERWRITE_FLAG="--overwrite"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ "$WORKERS" =~ ^[0-9]+$ ]] || { echo "--workers must be nonnegative" >&2; exit 2; }
[[ "$MAX_HOURS" =~ ^[1-9][0-9]*$ ]] || { echo "--max-hours must be positive" >&2; exit 2; }

if [[ "$FOLDER" != /* ]]; then
    FOLDER="$PROJECT_DIR/$FOLDER"
fi
if [[ "$DATA_DIR" != /* ]]; then
    DATA_DIR="$PROJECT_DIR/$DATA_DIR"
fi
[[ -d "$FOLDER" ]] || { echo "Folder not found: $FOLDER" >&2; exit 1; }
[[ -d "$DATA_DIR/data/train" ]] || {
    echo "Active-matter dataset not found under: $DATA_DIR" >&2; exit 1;
}

PYTHON="$PROJECT_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON" >&2; exit 1; }

shopt -s nullglob
CHECKPOINTS=("$FOLDER"/*.pt)
shopt -u nullglob
VALID_CHECKPOINTS=()
for checkpoint in "${CHECKPOINTS[@]}"; do
    [[ -f "$checkpoint" && "$(basename "$checkpoint")" != .* ]] && VALID_CHECKPOINTS+=("$checkpoint")
done
(( ${#VALID_CHECKPOINTS[@]} > 0 )) || {
    echo "No top-level *.pt checkpoints found in $FOLDER" >&2; exit 1;
}

echo "Considering ${#VALID_CHECKPOINTS[@]} top-level checkpoint(s); nested folders are ignored:"
printf '  %s\n' "${VALID_CHECKPOINTS[@]}"

cd "$PROJECT_DIR"
mkdir -p logs
JOB_ID=$(clean_sbatch --parsable \
  --job-name=jepa-bulk-eval \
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
  --output="logs/bulk_checkpoint_eval_%j.out" \
  --error="logs/bulk_checkpoint_eval_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"
    \"$PYTHON\" -m src.evaluation.bulk_score_checkpoints \\
      \"$FOLDER\" \\
      --data \"$DATA_DIR\" \\
      --device cuda \\
      --workers $WORKERS $OVERWRITE_FLAG
  ")

echo "Submitted bulk checkpoint evaluation: $JOB_ID"
echo "Account: $SLURM_ACCOUNT"
echo "Follow: tail -f $PROJECT_DIR/logs/bulk_checkpoint_eval_${JOB_ID}.out"
echo "Combined CSV: $FOLDER/score_bulk.csv"
