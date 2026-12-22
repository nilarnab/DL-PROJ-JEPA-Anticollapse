#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_guided_num_slices_sweep.sh [options]

Submits four guided Slow SVReg pipelines with selected-direction counts K of
512, 1024, 2048, and 4096. The candidate multiplier is shared by every job.

Options:
  --candidate-multiplier N    Candidate-to-selected ratio (default: 8)
  --batch-size N              Samples per GPU batch (default: 8)
  --window-size N             Context and target frames (default: 4)
  --epochs N                  Training epochs (default: 29)
  --max-hours N               Slurm wall-time limit for each job (default: 24)
  --projection-log-batches N  Save first N projection batches/epoch (default: 0)
  -h, --help                  Show this help
EOF
}

CANDIDATE_MULTIPLIER=8
BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
PROJECTION_LOG_BATCHES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --candidate-multiplier)
            CANDIDATE_MULTIPLIER="${2:?Missing value for --candidate-multiplier}"
            shift 2
            ;;
        --batch-size) BATCH_SIZE="${2:?Missing value for --batch-size}"; shift 2 ;;
        --window-size) WINDOW_SIZE="${2:?Missing value for --window-size}"; shift 2 ;;
        --epochs) EPOCHS="${2:?Missing value for --epochs}"; shift 2 ;;
        --max-hours) MAX_HOURS="${2:?Missing value for --max-hours}"; shift 2 ;;
        --projection-log-batches)
            PROJECTION_LOG_BATCHES="${2:?Missing value for --projection-log-batches}"
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

echo "Submitting stage-2 guided K sweep: K=512,1024,2048,4096; ratio=$CANDIDATE_MULTIPLIER"
for num_slices in 512 1024 2048 4096; do
    bash "$SCRIPT_DIR/submit_slow_svreg_guided_sample_pipeline.sh" \
      --batch-size "$BATCH_SIZE" \
      --window-size "$WINDOW_SIZE" \
      --epochs "$EPOCHS" \
      --max-hours "$MAX_HOURS" \
      --num-slices "$num_slices" \
      --candidate-multiplier "$CANDIDATE_MULTIPLIER" \
      --projection-log-batches "$PROJECTION_LOG_BATCHES"
done
