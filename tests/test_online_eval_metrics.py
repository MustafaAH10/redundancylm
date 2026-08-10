import pytest

from run_train import _robust_delta_summary


def test_online_eval_metrics_average_corruptions_within_document() -> None:
    summary = _robust_delta_summary(
        [1.0, -1.0, 0.4, 0.2],
        [0, 0, 1, 1],
    )

    assert summary["mean"] == pytest.approx(0.15)
    assert summary["median"] == pytest.approx(0.15)
    assert summary["trimmed_mean"] == pytest.approx(0.15)
    assert summary["help_fraction"] == pytest.approx(0.5)
