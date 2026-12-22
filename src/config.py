from __future__ import annotations
from pathlib import Path
from omegaconf import OmegaConf
BASELINE_DEFAULTS = OmegaConf.create({'dataset': {'name': 'active_matter', 'num_frames': 4, 'num_chans': 11, 'resolution': 224, 'offset': 1}, 'model': {'name': 'cnn', 'objective': 'jepa'}, 'train': {'target_global_batch_size': 256, 'num_workers': 4, 'seed': 42, 'save_best_only': True, 'regularizer': 'vicreg', 'svreg_coeff': 40.0, 'svreg_num_chunks': 5, 'svreg_sample_mode': 'spatial'}})

def load_config(path, overrides=()):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    supplied = OmegaConf.load(path)
    supplied.pop('defaults', None)
    config = OmegaConf.merge(BASELINE_DEFAULTS, supplied)
    if overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(config)
    return config
