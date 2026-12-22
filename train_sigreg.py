"""Train global SIGReg using the original Active Matter JEPA pipeline."""
import argparse
import os
from pathlib import Path
from train_baseline import seed_everything
from src.config import load_config
from src.data import build_split_dataloaders
from src.losses.sigreg import SIGRegLoss
from src.models import build_baseline_jepa
from src.training import Trainer


# 00. Construct the SIGReg objective using the existing course YAML.
def build_objective(config):
    return SIGRegLoss(
        sim_coeff=float(config.train.sim_coeff),
        bcs_coeff=float(config.train.bcs_coeff),
        num_slices=int(config.train.num_slices),
    )


def main():
    # 01. Read command-line options and existing course configuration.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('train_activematter_fall26.yaml'))
    parser.add_argument('--data', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--device', default=None)
    parser.add_argument('--workers', type=int)
    parser.add_argument('overrides', nargs='*')
    args = parser.parse_args()
    config = load_config(args.config, ['train.run_name=sigreg-baseline', *args.overrides, 'train.regularizer=sigreg'])
    seed_everything(int(config.train.seed))
    # 02. Resolve data and load original train/validation splits without labels for training.
    if args.data is None:
        root = os.environ.get('THE_WELL_DATA_DIR')
        if not root:
            parser.error('Pass --data or set THE_WELL_DATA_DIR')
        args.data = Path(root) / 'active_matter'
    config.train.include_labels = False
    workers = int(config.train.num_workers) if args.workers is None else args.workers
    loaders = build_split_dataloaders(args.data, config, splits=('train', 'val'),
                                    training=True, num_workers=workers)
    # 03. Reuse the original encoder and predictor.
    model = build_baseline_jepa(config)
    print(f'encoder parameters: {sum(p.numel() for p in model.encoder.parameters()):,}')
    print(f'predictor parameters: {sum(p.numel() for p in model.predictor.parameters()):,}')
    # 04. Replace only VICReg with SIGReg.
    objective = build_objective(config)
    print("regularizer: sigreg")
    # 05. Reuse the existing optimizer, scheduler and checkpoint logic.
    trainer = Trainer(model=model, objective=objective, train_loader=loaders['train'],
                      val_loader=loaders['val'], config=config, device=args.device,
                      output_dir=args.output, resume_from=args.resume)
    # 06. Execute the unchanged training loop.
    history = trainer.fit()
    for row in history:
        print(row)


if __name__ == '__main__':
    main()
