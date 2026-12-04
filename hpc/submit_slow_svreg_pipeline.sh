#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/DL-PROJ-JEPA-Anticollapse}"
DATA_DIR="${THE_WELL_DATA_DIR:-$PROJECT_DIR/data}"
PYTHON="$PROJECT_DIR/.venv/bin/python"
RUN_DIR="$PROJECT_DIR/checkpoints/slow-svreg"
CHECKPOINT="$RUN_DIR/best.pt"
EMBEDDINGS="$RUN_DIR/slow_svreg_embeddings.npz"
SCORE_OUTPUT="$RUN_DIR/score.txt"

cd "$PROJECT_DIR"
mkdir -p logs "$RUN_DIR"
if [[ ! -x "$PYTHON" ]]; then
    echo "Missing $PYTHON. Run hpc/setup_cpu.sh from the OOD CPU session first." >&2
    exit 1
fi
if [[ ! -d "$DATA_DIR/active_matter/data/train" ]]; then
    echo "Missing active-matter dataset under $DATA_DIR/active_matter" >&2
    exit 1
fi

JOB_ID=$(sbatch --parsable \
  --job-name=slow-svreg-all \
  --account=ds_ga_1008_002-2026fa \
  --partition=c12m85-a100-1 \
  --gres=gpu:a100:1 \
  --cpus-per-task=12 \
  --mem=64G \
  --time=24:00:00 \
  --requeue \
  --open-mode=append \
  --chdir="$PROJECT_DIR" \
  --output="logs/slow_svreg_pipeline_%j.out" \
  --error="logs/slow_svreg_pipeline_%j.err" \
  --wrap="
    set -euo pipefail
    export PYTHONUNBUFFERED=1
    export THE_WELL_DATA_DIR=\"$DATA_DIR\"

    \"$PYTHON\" -c \"import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))\"

    RESUME_ARGS=()
    if [[ -f \"$CHECKPOINT\" ]]; then
      echo \"Resuming training from $CHECKPOINT\"
      RESUME_ARGS=(--resume \"$CHECKPOINT\")
    fi

    echo \"=== Training Slow SVReg ===\"
    \"$PYTHON\" train_slow_svreg.py \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$PROJECT_DIR/checkpoints\" \\
      --device cuda \\
      \"\${RESUME_ARGS[@]}\"

    if [[ ! -f \"$CHECKPOINT\" ]]; then
      echo \"Training finished without creating $CHECKPOINT\" >&2
      exit 1
    fi

    echo \"=== Extracting embeddings from best checkpoint ===\"
    \"$PYTHON\" -m src.evaluation.extract_embeddings \\
      \"$CHECKPOINT\" \\
      --data \"$DATA_DIR/active_matter\" \\
      --output \"$EMBEDDINGS\" \\
      --device cuda \\
      --workers 12

    if [[ ! -f \"$EMBEDDINGS\" ]]; then
      echo \"Embedding extraction finished without creating $EMBEDDINGS\" >&2
      exit 1
    fi

    echo \"=== Scoring test embeddings ===\"
    \"$PYTHON\" score.py \\
      --test \\
      --data \"$DATA_DIR/active_matter\" \\
      \"$EMBEDDINGS\" | tee \"$SCORE_OUTPUT\"

    echo \"=== Pipeline complete ===\"
    echo \"Best checkpoint: $CHECKPOINT\"
    echo \"Embeddings: $EMBEDDINGS\"
    echo \"Score receipt: $SCORE_OUTPUT\"
  ")

echo "Submitted Slow SVReg pipeline: $JOB_ID"
echo "Follow it with: tail -f $PROJECT_DIR/logs/slow_svreg_pipeline_${JOB_ID}.out"
echo "Check status with: squeue -j $JOB_ID"
