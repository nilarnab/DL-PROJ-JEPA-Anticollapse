from pathlib import Path

from src.evaluation.bulk_score_checkpoints import (
    discover_checkpoints,
    is_validation_score,
    parse_score_text,
)


def test_discover_checkpoints_uses_only_top_level(tmp_path: Path):
    (tmp_path / "best.pt").write_bytes(b"checkpoint")
    (tmp_path / "epoch-0010.pt").write_bytes(b"checkpoint")
    (tmp_path / "notes.txt").write_text("ignore")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "nested.pt").write_bytes(b"checkpoint")

    found = discover_checkpoints(tmp_path)

    assert [path.name for path in found] == ["best.pt", "epoch-0010.pt"]


def test_parse_score_text_extracts_requested_metrics():
    text = """MSE on val
file F linear alpha linear zeta linear lambda knn alpha knn zeta knn k
/scratch/run/best_embedding_bulk.npz 4 0.0321 0.1312 0.0816 0.001 0.0063 0.1410 0.0736 20
"""

    assert parse_score_text(text) == {
        "linear_alpha": 0.0321,
        "linear_zeta": 0.1312,
        "linear_score": 0.0816,
        "knn_alpha": 0.0063,
        "knn_zeta": 0.1410,
        "knn_score": 0.0736,
    }


def test_test_score_is_not_reusable_for_validation():
    assert is_validation_score("MSE on val\nfile ...")
    assert not is_validation_score("MSE on test\nfile ...")
