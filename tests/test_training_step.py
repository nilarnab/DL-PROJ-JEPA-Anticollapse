import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from src.encoders import ConvEncoder
from src.losses import VICRegLoss
from src.models import JEPA
from src.predictors import ConvPredictor
from src.training import Trainer


class SyntheticWindows(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        context = torch.randn(11, 4, 32, 32, generator=generator)
        return {
            "context": context,
            "target": context + 0.01,
            "physical_params": torch.zeros(2),
            "id": f"synthetic:{index}:0",
        }


def test_one_training_epoch_and_checkpoint(tmp_path):
    encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    model = JEPA(encoder, ConvPredictor(encoder.output_dim))
    loader = DataLoader(SyntheticWindows(), batch_size=1)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.05,
                "batch_size": 1,
                "target_global_batch_size": 2,
                "num_epochs": 1,
                "max_steps": 1,
                "max_val_steps": 1,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 1e-6,
                "save_every": 1,
                "run_name": "test",
            },
            "out_path": str(tmp_path),
        }
    )
    logged_epochs = []
    trainer = Trainer(
        model=model,
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
        epoch_logger=logged_epochs.append,
    )

    history = trainer.fit()

    assert len(history) == 1
    assert logged_epochs == history
    assert trainer.global_step == 1
    assert torch.isfinite(torch.tensor(history[0]["train/loss"]))
    checkpoint = tmp_path / "test" / "best.pt"
    assert checkpoint.is_file()
    assert not list((tmp_path / "test").glob("epoch-*.pt"))

    resumed_encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    resumed = Trainer(
        model=JEPA(resumed_encoder, ConvPredictor(resumed_encoder.output_dim)),
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
        resume_from=checkpoint,
    )
    assert resumed.start_epoch == 1
    assert resumed.global_step == 1
    assert torch.isfinite(torch.tensor(resumed.best_val_loss))


def test_periodic_checkpoint_option_is_preserved(tmp_path):
    encoder = ConvEncoder(
        in_channels=11,
        dims=[4, 8, 16, 32, 32],
        num_res_blocks=[1, 1, 1, 1, 1],
        num_frames=4,
    )
    loader = DataLoader(SyntheticWindows(), batch_size=1)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.05,
                "batch_size": 1,
                "target_global_batch_size": 2,
                "num_epochs": 1,
                "max_steps": 1,
                "max_val_steps": 1,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 1e-6,
                "save_best_only": False,
                "save_every": 1,
                "run_name": "periodic",
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=JEPA(encoder, ConvPredictor(encoder.output_dim)),
        objective=VICRegLoss(num_chunks=1),
        train_loader=loader,
        val_loader=loader,
        config=config,
        device="cpu",
    )

    trainer.fit()

    assert (tmp_path / "periodic" / "epoch-0001.pt").is_file()
    assert not (tmp_path / "periodic" / "best.pt").exists()


def test_ranked_checkpoint_retention_keeps_eight_lowest_validation_losses(tmp_path):
    model = torch.nn.Linear(2, 2)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.0,
                "batch_size": 1,
                "num_epochs": 1,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 0.0,
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=model,
        objective=torch.nn.Identity(),
        train_loader=[None],
        val_loader=[None],
        config=config,
        device="cpu",
    )
    run_dir = tmp_path / "ranked"

    for epoch, loss in enumerate((8.0, 3.0, 10.0, 1.0, 5.0, 9.0, 2.0, 7.0, 4.0, 6.0), start=1):
        trainer._save_ranked_checkpoint(
            run_dir=run_dir,
            epoch=epoch,
            val_loss=loss,
            keep=8,
        )

    checkpoints = [run_dir / f"best_{rank}.pt" for rank in range(1, 9)]
    losses = [
        torch.load(path, map_location="cpu", weights_only=False)["validation_loss"]
        for path in checkpoints
    ]
    assert losses == list(map(float, range(1, 9)))
    assert (run_dir / "best.pt").is_symlink()
    assert (run_dir / "best.pt").resolve() == checkpoints[0].resolve()
    assert trainer.best_val_loss == 1.0

    assert trainer._save_ranked_checkpoint(
        run_dir=run_dir,
        epoch=11,
        val_loss=20.0,
        keep=8,
    ) is None
    assert not (run_dir / ".best_epoch_11.candidate.pt").exists()


def test_every_tenth_epoch_is_always_saved(tmp_path):
    model = torch.nn.Linear(2, 2)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.0,
                "batch_size": 1,
                "num_epochs": 10,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 0.0,
                "save_best_only": True,
                "run_name": "safety",
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=model,
        objective=torch.nn.Identity(),
        train_loader=[None],
        val_loader=[None],
        config=config,
        device="cpu",
    )
    trainer.train_epoch = lambda epoch: {"loss": float(10 - epoch)}
    trainer.validate = lambda: {"loss": 1.0}

    trainer.fit()

    checkpoint = tmp_path / "safety" / "epoch-0010.pt"
    assert checkpoint.is_file()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["epoch"] == 10
    assert not (tmp_path / "safety" / "epoch-0000.pt").exists()


def test_requested_epoch_checkpoint_is_saved(tmp_path):
    model = torch.nn.Linear(2, 2)
    config = OmegaConf.create(
        {
            "train": {
                "lr": 1e-3,
                "weight_decay": 0.0,
                "batch_size": 1,
                "num_epochs": 29,
                "lr_scheduler_warmup_epochs": 0,
                "min_lr": 0.0,
                "save_best_only": True,
                "checkpoint_epochs": [29],
                "run_name": "milestone",
            },
            "out_path": str(tmp_path),
        }
    )
    trainer = Trainer(
        model=model,
        objective=torch.nn.Identity(),
        train_loader=[None],
        val_loader=[None],
        config=config,
        device="cpu",
    )
    trainer.start_epoch = 28
    trainer.train_epoch = lambda epoch: {"loss": 1.0}
    trainer.validate = lambda: {"loss": 1.0}

    trainer.fit()

    checkpoint = tmp_path / "milestone" / "epoch-0029.pt"
    assert checkpoint.is_file()
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["epoch"] == 29
