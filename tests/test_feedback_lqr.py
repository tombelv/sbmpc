"""Feedback-MPPI comparisons against discrete LQR and published pendulum gains."""

import csv
import os
from pathlib import Path

import numpy as np

from .feedback_lqr import load_config, pendulum_sweep


def test_feedback_lqr_figure2():
    cfg, task = load_config()
    assert task["sample_counts"] == [1000, 10000, 100000, 1000000]
    if os.environ.get("SBMPC_FULL_FIGURE") != "1":
        task["sample_counts"] = task["sample_counts"][:2]
    result = pendulum_sweep(cfg, **task)
    np.testing.assert_allclose(result.lqr, [-2.33299, -2.34252], atol=1e-5)
    # Approximate coordinates of the range and median bars in Fig. 2
    # of arXiv:2506.14855v3. Allow for digitization and float32 rounding.
    with Path(__file__).with_name("figure2.csv").open() as file:
        expected = {
            (int(row["samples"]), row["case"], row["component"]): [
                float(row[k]) for k in ("min", "median", "max")
            ]
            for row in csv.DictReader(file)
        }
    for i, count in enumerate(result.sample_counts):
        for j, case in enumerate(result.cases):
            for c, component in enumerate(("angle", "velocity")):
                key = (count, case, component)
                actual = np.percentile(result.gains[i, j, :, c], [0, 50, 100])
                np.testing.assert_allclose(
                    actual, expected[key], rtol=0, atol=0.001, err_msg=str(key)
                )
