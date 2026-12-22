#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash hpc/submit_guided_ratio_sweep.sh [options]

Submits four guided Slow SVReg pipelines with K=1024 and candidate ratios
4, 6, 10, and 12. All other settings are shared.

Options:
  --batch-size N              Samples per GPU batch (default: 8)
  --window-size N             Context and target frames (default: 4)
  --epochs N                  Training epochs (default: 29)
  --max-hours N               Slurm wall-time limit for each job (default: 24)
  --projection-log-batches N  Save first N projection batches/epoch (default: 0)
  -h, --help                  Show this help
EOF
}

BATCH_SIZE=8
WINDOW_SIZE=4
EPOCHS=29
MAX_HOURS=24
PROJECTION_LOG_BATCHES=0

while [[ $# -gt 0 ]]; do
    case "$1" in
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

echo "Submitting stage-1 guided ratio sweep: K=1024; ratios=4,6,10,12"
for ratio in 4 6 10 12; do
    bash "$SCRIPT_DIR/submit_slow_svreg_guided_sample_pipeline.sh" \
      --batch-size "$BATCH_SIZE" \
      --window-size "$WINDOW_SIZE" \
      --epochs "$EPOCHS" \
      --max-hours "$MAX_HOURS" \
      --num-slices 1024 \
      --candidate-multiplier "$ratio" \
      --projection-log-batches "$PROJECTION_LOG_BATCHES"
done
