#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"

cd "$PROJECT_DIR"
mkdir -p logs
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing $PYTHON. Run hpc/setup_cpu.sh from the OOD CPU session first." >&2
    exit 1
fi

JOB_ID=$(sbatch --parsable \
  --job-name=jepa-smoke \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=00:30:00 \
  --requeue \
  --chdir="$PROJECT_DIR" \
  --output="logs/jepa_smoke_%j.out" \
  --error="logs/jepa_smoke_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    \"$PYTHON\" train_baseline.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      train.num_epochs=1 \\
      train.max_steps=10 \\
      train.max_val_steps=3 \\
      train.target_global_batch_size=8 \\
      train.save_every=1 \\
      train.run_name=baseline-smoke
  ")

echo "Submitted smoke test: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/jepa_smoke_${JOB_ID}.out"
