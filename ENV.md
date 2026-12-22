# Environment and Reproduction

This file describes the environment and command used for the final Slow SVReg
with Anti-Cluster Regularization experiment.

## Environment

- GPU: 1 NVIDIA A100-SXM4, 40 GB
- CPU allocation: 12 cores
- System memory: 64 GB
- Python: 3.11.18
- PyTorch: 2.15.0
- CUDA: 13.2
- cuDNN: 9.2.6
- Numerical precision: FP32

Create the environment from the project root:

```bash
python3 -m pip install --user uv
export PATH="$HOME/.local/bin:$PATH"
export PROJECT_DIR="$PWD"
bash hpc/setup_cpu.sh
source .venv/bin/activate
wandb login
```

The Active Matter dataset is expected at:

```text
data/active_matter/data/{train,valid,test}
```

## Final configuration

The final model used the convolutional encoder and gated residual predictor
with the following settings:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Context / target frames | 4 / 4 |
| Batch size | 8 |
| Optimization batch after accumulation | 256 |
| Encoder dimensions | `[16, 32, 64, 128, 128]` |
| Encoder residual blocks | `[3, 3, 3, 9, 3]` |
| Latent dimension | 128 |
| Gated-predictor initialization | 0.1 |
| Training epochs | 100 |
| Optimizer | AdamW, betas `(0.9, 0.95)` |
| Learning rate | `1e-3` |
| Minimum learning rate | `1e-6` |
| Weight decay | `0.05` |
| Schedule | 2-epoch warm-up, then cosine decay |
| Prediction coefficient | 2 |
| SVReg coefficient | 40 |
| SVReg sampling / chunks | pooled / 1 |
| Projection directions | 1,024 |
| Slow-feature fraction | 0.125 |
| Slow-loss coefficient | 0.025 |
| Anti-cluster coefficient | 1.0 |
| Anti-cluster epsilon | `1e-4` |
| Input noise standard deviation | 1.0 |

This is the non-EMA Anti-Cluster model.

## Training

From an Open OnDemand CPU session, submit the complete 100-epoch pipeline:

```bash
export PROJECT_DIR="/scratch/$USER/DL-PROJ-JEPA-Anticollapse"
export THE_WELL_DATA_DIR="$PROJECT_DIR/data"
cd "$PROJECT_DIR"

bash hpc/submit_slow_svreg_quantile_pipeline.sh \
  --batch-size 8 \
  --window-size 4 \
  --epochs 100 \
  --max-hours 48 \
  --quantile-coeff 1.0
```

## Evaluation

Use validation scores for checkpoint selection:

```bash
bash hpc/submit_bulk_checkpoint_evaluation.sh \
  "checkpoints/<job-id>-slow-svreg-quantile-q1p0"
```

After selecting the final checkpoint, reproduce the submitted test score with:

```bash
.venv/bin/python score.py \
  --test \
  --data "$THE_WELL_DATA_DIR/active_matter" \
  keel_crew.npz
```
