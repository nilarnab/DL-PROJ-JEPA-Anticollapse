#!/usr/bin/env bash
#SBATCH --job-name=jepa-sigreg
#SBATCH --account=ds_ga_1008_002-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/jepa_sigreg_%j.out
#SBATCH --error=logs/jepa_sigreg_%j.err
set -euo pipefail

# 01. Resolve project, Python and data paths on NYU HPC.
cd "${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
PY="$PWD/.venv/bin/python"
DATA="${THE_WELL_DATA_DIR:-$PWD/data}/active_matter"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
MODE=${1:-full}
[[ -x "$PY" ]] || { echo "Missing $PY; run hpc/setup_cpu.sh first" >&2; exit 1; }
[[ -d "$DATA/data/train" && -d "$DATA/data/valid" && -d "$DATA/data/test" ]] || { echo "Missing dataset splits under $DATA" >&2; exit 1; }
"$PY" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'

# 02. Select an isolated run name and bounded smoke-test settings.
case "$MODE" in
  smoke)
    RUN=sigreg-smoke
    EXTRA=(train.num_epochs=1 train.max_steps=10 train.max_val_steps=3 train.target_global_batch_size=8 train.lr_scheduler_warmup_epochs=0)
    ;;
  full)
    RUN=sigreg-baseline
    EXTRA=()
    ;;
  eval)
    # 05. Export frozen embeddings using the final full-run checkpoint.
    CHECKPOINT=checkpoints/sigreg-baseline/epoch-0030.pt
    OUT=checkpoints/sigreg_baseline_epoch30.npz
    [[ -s "$CHECKPOINT" ]] || { echo "Missing $CHECKPOINT; complete full training first" >&2; exit 1; }
    "$PY" -m src.evaluation.extract_embeddings "$CHECKPOINT" \
      --data "$DATA" --output "$OUT" --device cuda --workers 12
    # 06. Official validation scoring only; no test scoring for tuning.
    "$PY" score.py --data "$DATA" "$OUT" | tee checkpoints/sigreg_validation_scores.txt
    if grep -q 'invalid:' checkpoints/sigreg_validation_scores.txt; then
      echo 'Embedding archive failed official scorer checks' >&2
      exit 1
    fi
    exit 0
    ;;
  *) echo 'Usage: sbatch hpc/run_sigreg.sh {smoke|full|eval}' >&2; exit 2 ;;
esac

# 03. Resume the latest complete epoch checkpoint after interruption.
RESUME=()
RUN_DIR="checkpoints/$RUN"
if [[ -d "$RUN_DIR" ]]; then
  LATEST=$(find "$RUN_DIR" -maxdepth 1 -type f -name 'epoch-*.pt' -size +0c -print | sort | tail -n 1)
  if [[ -n "$LATEST" ]]; then
    RESUME=(--resume "$LATEST")
    echo "Resuming $LATEST"
  fi
fi

# 04. Train with the existing YAML, model and Trainer. Save each epoch.
"$PY" train_sigreg.py --data "$DATA" --output checkpoints --device cuda --workers 12 \
  "${RESUME[@]}" "train.run_name=$RUN" train.save_best_only=false train.save_every=1 "${EXTRA[@]}"
