from __future__ import annotations
import argparse
import os
import random
from pathlib import Path
import numpy as np
import torch
from src.config import load_config
from src.data import build_split_dataloaders
from src.losses import SVRegLoss, VICRegLoss
from src.models import build_baseline_jepa
from src.training import Trainer

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_objective(config):
    method = str(config.train.get('regularizer', 'vicreg')).lower()
    if method == 'vicreg':
        return VICRegLoss(sim_coeff=float(config.train.sim_coeff), std_coeff=float(config.train.std_coeff), cov_coeff=float(config.train.cov_coeff))
    if method == 'svreg':
        return SVRegLoss(sim_coeff=float(config.train.sim_coeff), svreg_coeff=float(config.train.svreg_coeff), num_slices=int(config.train.get('num_slices', 1024)), num_chunks=int(config.train.svreg_num_chunks), sample_mode=str(config.train.svreg_sample_mode))
    raise ValueError(f'Unknown train.regularizer={method!r}; choose vicreg or svreg')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('train_activematter_fall26.yaml'))
    parser.add_argument('--data', type=Path, default=None, help='Path to the active_matter folder')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--resume', type=Path, default=None, help='Resume a training checkpoint')
    parser.add_argument('--device', default=None, help='cuda, mps, or cpu')
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('overrides', nargs='*', help='OmegaConf dot-list overrides, e.g. train.num_epochs=1')
    args = parser.parse_args()
    config = load_config(args.config, args.overrides)
    seed_everything(int(config.train.seed))
    if args.data is None:
        well_root = os.environ.get('THE_WELL_DATA_DIR')
        if not well_root:
            parser.error('Pass --data or set THE_WELL_DATA_DIR')
        data_dir = Path(well_root) / 'active_matter'
    else:
        data_dir = args.data
    workers = int(config.train.num_workers) if args.workers is None else args.workers
    loaders = build_split_dataloaders(data_dir, config, splits=('train', 'val'), training=True, num_workers=workers)
    model = build_baseline_jepa(config)
    objective = build_objective(config)
    print(f'regularizer: {config.train.regularizer}')
    print(f'encoder parameters: {sum((p.numel() for p in model.encoder.parameters())):,}')
    print(f'predictor parameters: {sum((p.numel() for p in model.predictor.parameters())):,}')
    trainer = Trainer(model=model, objective=objective, train_loader=loaders['train'], val_loader=loaders['val'], config=config, device=args.device, output_dir=args.output, resume_from=args.resume)
    trainer.fit()
if __name__ == '__main__':
    main()
