#!/usr/bin/env bash
set -euo pipefail
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/slurm_submit_env.sh"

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
[[ -x "$PYTHON" ]] || { echo "Missing $PYTHON" >&2; exit 1; }
if ! "$PYTHON" -c "import wandb" >/dev/null 2>&1; then
    echo "Missing wandb. Run: python -m pip install -r requirements.txt" >&2
    exit 1
fi

if [[ "$MODE" == "smoke" ]]; then
    JOB_NAME="guided-svreg-smoke"
    TIME_LIMIT="00:30:00"
else
    JOB_NAME="guided-svreg"
    TIME_LIMIT="24:00:00"
fi

JOB_ID=$(clean_sbatch --parsable \
  --job-name="$JOB_NAME" \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --nodes=1 \
  --ntasks=1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time="$TIME_LIMIT" \
  --export=ALL \
  --no-requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/guided_slow_svreg_%j.out" \
  --error="logs/guided_slow_svreg_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"
    if [[ \"$MODE\" == \"smoke\" ]]; then
      RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-guided-sample-smoke\"
    else
      RUN_NAME=\"\${SLURM_JOB_ID}-slow-svreg-guided-sample\"
    fi
    RUN_DIR=\"$PROJECT_DIR/checkpoints/\$RUN_NAME\"
    export WANDB_DIR=\"\$RUN_DIR/wandb\"
    export WANDB_RUN_ID=\"guided-slow-svreg-\${SLURM_JOB_ID}\"
    mkdir -p \"\$WANDB_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    if [[ \"$MODE\" == \"smoke\" ]]; then
      \"$PYTHON\" train_slow_svreg_guided_sample.py \\
        --data \"$DATA_DIR/active_matter\" \\
        --output \"$PROJECT_DIR/checkpoints\" \\
        --device cuda \\
        train.num_epochs=1 \\
        train.max_steps=40 \\
        train.max_val_steps=3 \\
        train.target_global_batch_size=8 \\
        train.run_name=\"\$RUN_NAME\"
    else
      CHECKPOINT=\"\$RUN_DIR/best.pt\"
      RESUME_ARGS=()
      if [[ -f \"\$CHECKPOINT\" ]]; then
        RESUME_ARGS=(--resume \"\$CHECKPOINT\")
      fi
      \"$PYTHON\" train_slow_svreg_guided_sample.py \\
        --data \"$DATA_DIR/active_matter\" \\
        --output \"$PROJECT_DIR/checkpoints\" \\
        --device cuda \\
        \"\${RESUME_ARGS[@]}\" \\
        train.run_name=\"\$RUN_NAME\"
    fi
  ")

echo "Submitted $MODE guided Slow SVReg job: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/guided_slow_svreg_${JOB_ID}.out"
