from redundancy_utils import build_ce_arrays
from run_train import ScoreEntry, _store_score


def test_interleaved_decoder_outputs_follow_datum_order() -> None:
    arrays = build_ce_arrays([1, 2], [3], train_target=False)
    entries = [
        ScoreEntry(0, 0, 0, arrays),
        ScoreEntry(0, 1, 0, arrays),
        ScoreEntry(0, None, 0, arrays),
        ScoreEntry(1, 0, 0, arrays),
        ScoreEntry(1, 1, 0, arrays),
        ScoreEntry(1, None, 0, arrays),
    ]
    with_scores = [[[[]], [[]]], [[[]], [[]]]]
    baseline_scores = [[[]], [[]]]

    for value, entry in enumerate(entries):
        _store_score([float(value)], entry, with_scores, baseline_scores)

    assert with_scores == [[[[0.0]], [[1.0]]], [[[3.0]], [[4.0]]]]
    assert baseline_scores == [[[2.0]], [[5.0]]]
