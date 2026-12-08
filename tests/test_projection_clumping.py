import json

import numpy as np

from src.evaluation.analyze_projection_clumping import (
    analyze_file,
    direction_statistics,
    iter_epochs,
)


def test_direction_statistics_separates_uniform_and_two_clumps():
    matrix = np.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
            [4.0, 6.0],
            [5.0, 6.0],
            [6.0, 6.0],
            [7.0, 6.0],
        ]
    )

    _, gap, gain = direction_statistics(matrix)

    assert np.allclose(gap, [1.0 / 7.0, 1.0])
    assert gain[1] == 1.0
    assert gain[1] > gain[0]


def test_stream_and_analyze_projection_json(tmp_path):
    path = tmp_path / "projections.json"
    values = {
        "job_id": "123",
        "num_directions": 2,
        "epochs": [
            {
                "epoch": 1,
                "batches": {
                    "0": {
                        f"sample_{index + 1}": {
                            "id": str(index),
                            "projections": [float(index), 0.0 if index < 4 else 6.0],
                        }
                        for index in range(8)
                    }
                },
            },
            {
                "epoch": 2,
                "batches": {
                    "0": {
                        f"sample_{index + 1}": {
                            "id": str(index),
                            "projections": [float(index), float(index)],
                        }
                        for index in range(8)
                    }
                },
            },
        ],
    }
    path.write_text(json.dumps(values))

    assert [payload["epoch"] for payload in iter_epochs(path, chunk_size=17)] == [1, 2]
    rows = analyze_file(path, null_samples=1_000)

    assert [row["epoch"] for row in rows] == [1, 2]
    assert rows[0]["batches"] == 1
    assert rows[0]["directions"] == 2
    assert rows[0]["mean_gap_ratio"] > rows[1]["mean_gap_ratio"]
