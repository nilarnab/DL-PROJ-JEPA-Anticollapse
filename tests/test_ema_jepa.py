import torch
from omegaconf import OmegaConf

from src.models import EMAJEPA
from src.training import load_checkpoint, save_checkpoint


def _model(decay=0.5):
    return EMAJEPA(
        encoder=torch.nn.Linear(3, 2, bias=False),
        predictor=torch.nn.Linear(2, 2, bias=False),
        ema_decay=decay,
    )


def test_ema_target_starts_equal_and_is_frozen():
    model = _model()

    assert all(not parameter.requires_grad for parameter in model.target_encoder.parameters())
    for online, target in zip(
        model.encoder.parameters(), model.target_encoder.parameters(), strict=True
    ):
        torch.testing.assert_close(online, target)


def test_ema_update_moves_target_toward_online_encoder():
    model = _model(decay=0.75)
    with torch.no_grad():
        model.encoder.weight.fill_(4.0)
        model.target_encoder.weight.fill_(0.0)

    model.update_target_encoder()

    torch.testing.assert_close(model.target_encoder.weight, torch.ones_like(model.target_encoder.weight))


def test_target_branch_is_detached_and_encode_uses_teacher():
    model = _model()
    context = torch.randn(4, 3)
    target = torch.randn(4, 3)

    outputs = model(context, target)
    outputs["prediction"].sum().backward()

    assert model.encoder.weight.grad is not None
    assert model.target_encoder.weight.grad is None
    torch.testing.assert_close(model.encode(target), model.target_encoder(target))


def test_train_keeps_target_encoder_in_eval_mode():
    model = _model()
    model.train()

    assert model.encoder.training
    assert model.predictor.training
    assert not model.target_encoder.training


def test_checkpoint_round_trip_preserves_online_and_target_encoders(tmp_path):
    model = _model()
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=1e-3,
    )
    with torch.no_grad():
        model.encoder.weight.fill_(2.0)
        model.target_encoder.weight.fill_(3.0)
    checkpoint_path = tmp_path / "ema.pt"
    save_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        epoch=7,
        global_step=11,
        config=OmegaConf.create({"train": {"ema_decay": 0.5}}),
    )

    restored = _model()
    load_checkpoint(checkpoint_path, restored)

    torch.testing.assert_close(restored.encoder.weight, model.encoder.weight)
    torch.testing.assert_close(
        restored.target_encoder.weight, model.target_encoder.weight
    )
