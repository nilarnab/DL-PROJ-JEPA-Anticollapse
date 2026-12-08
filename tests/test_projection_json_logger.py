import json

import torch

from src.training import ProjectionJSONLogger


def test_projection_logger_uses_one_file_and_limits_batches(tmp_path):
    path = tmp_path / "123-projections.json"
    logger = ProjectionJSONLogger(
        path,
        job_id="123",
        num_directions=5,
        max_batches_per_epoch=2,
    )
    for batch_index in range(3):
        logger.log_batch(
            batch_index=batch_index,
            sample_ids=[f"id-{batch_index}-0", f"id-{batch_index}-1"],
            projections=torch.randn(2, 5),
        )
    logger.end_epoch(4)
    logger.log_batch(
        batch_index=0,
        sample_ids=["next-0", "next-1"],
        projections=torch.randn(2, 5),
    )
    logger.end_epoch(5)

    payload = json.loads(path.read_text())
    assert payload["job_id"] == "123"
    assert payload["num_directions"] == 5
    assert [item["epoch"] for item in payload["epochs"]] == [4, 5]
    assert set(payload["epochs"][0]["batches"]) == {"0", "1"}
    sample = payload["epochs"][0]["batches"]["0"]["sample_1"]
    assert sample["id"] == "id-0-0"
    assert len(sample["projections"]) == 5


def test_reopened_job_file_appends_an_epoch(tmp_path):
    path = tmp_path / "456-projections.json"
    first = ProjectionJSONLogger(path, job_id="456", num_directions=3)
    first.log_batch(
        batch_index=0,
        sample_ids=["a"],
        projections=torch.randn(1, 3),
    )
    first.end_epoch(1)

    resumed = ProjectionJSONLogger(path, job_id="456", num_directions=3)
    resumed.log_batch(
        batch_index=0,
        sample_ids=["b"],
        projections=torch.randn(1, 3),
    )
    resumed.end_epoch(2)

    payload = json.loads(path.read_text())
    assert [item["epoch"] for item in payload["epochs"]] == [1, 2]


def test_projection_logger_can_print_live_epoch_statistics(tmp_path, capsys):
    logger = ProjectionJSONLogger(
        tmp_path / "stats.json",
        job_id="789",
        num_directions=4,
        print_epoch_statistics=True,
    )
    logger.log_batch(
        batch_index=0,
        sample_ids=[str(index) for index in range(8)],
        projections=torch.randn(8, 4),
    )

    logger.end_epoch(3)

    output = capsys.readouterr().out
    assert "projection clumping diagnostics" in output
    assert "gap_clumped|std>=1%" in output
    assert output.rstrip().splitlines()[-1].lstrip().startswith("3")
