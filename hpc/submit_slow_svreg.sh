#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-full}"
if [[ "$MODE" != "full" && "$MODE" != "smoke" ]]; then
    echo "Usage: $0 [full|smoke]" >&2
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

if [[ "$MODE" == "smoke" ]]; then
    JOB_NAME="slow-svreg-smoke"
    TIME_LIMIT="00:30:00"
else
    JOB_NAME="slow-svreg"
    TIME_LIMIT="24:00:00"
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
  --output="logs/slow_svreg_%j.out" \
  --error="logs/slow_svreg_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    if [[ \"$MODE\" == \"smoke\" ]]; then
      \"$PYTHON\" train_slow_svreg.py \\
        --data \"$DATA_DIR/active_matter\" \\
        --output \"$PROJECT_DIR/checkpoints\" \\
        --device cuda \\
        train.num_epochs=1 \\
        train.max_steps=10 \\
        train.max_val_steps=3 \\
        train.target_global_batch_size=8 \\
        train.run_name=slow-svreg-smoke
    else
      CHECKPOINT=\"$PROJECT_DIR/checkpoints/slow-svreg/best.pt\"
      RESUME_ARGS=()
      if [[ -f \"\$CHECKPOINT\" ]]; then
        echo \"Resuming from \$CHECKPOINT\"
        RESUME_ARGS=(--resume \"\$CHECKPOINT\")
      fi
      \"$PYTHON\" train_slow_svreg.py \\
        --data \"$DATA_DIR/active_matter\" \\
        --output \"$PROJECT_DIR/checkpoints\" \\
        --device cuda \\
        \"\${RESUME_ARGS[@]}\"
    fi
  ")

echo "Submitted $MODE Slow SVReg job: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/slow_svreg_${JOB_ID}.out"
