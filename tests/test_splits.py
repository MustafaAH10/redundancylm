import csv
import json

import pytest

from redundancy_data import (
    document_hash,
    eligible_manifest_rows,
    ensure_eval_manifest,
    is_training_document,
    stable_window_offset,
)
from eval import parse_args as parse_eval_args, write_rows_csv
from run_train import LocalLogger, TrainConfig, config_from_run_state, parse_args


def test_evaluation_hashes_are_excluded_from_training() -> None:
    heldout = {document_hash("held out document")}
    assert not is_training_document(document_hash("held out document"), heldout)
    assert is_training_document(document_hash("training document"), heldout)


def test_window_offset_is_stable_and_first_is_zero() -> None:
    digest = document_hash("same text")
    first = stable_window_offset(digest, 1000, 512, "first", 42)
    random_a = stable_window_offset(digest, 1000, 512, "random", 42)
    random_b = stable_window_offset(digest, 1000, 512, "random", 42)
    assert first == 0
    assert random_a == random_b
    assert 0 <= random_a <= 488


def test_manifest_slices_only_rows_eligible_for_the_config() -> None:
    rows = [
        {
            "dataset_index": 0,
            "window_offsets": {"512:random:47": 3},
        },
        {
            "dataset_index": 1,
            "window_offsets": {
                "512:random:47": 7,
                "1024:random:47": 11,
            },
        },
        {
            "dataset_index": 2,
            "window_offsets": {"1024:random:47": 13},
        },
    ]

    eligible = eligible_manifest_rows(
        rows,
        document_len=1024,
        window_mode="random",
        seed=47,
    )

    assert [row["dataset_index"] for row in eligible] == [1, 2]


def test_complete_manifest_does_not_rescan_stream(tmp_path, monkeypatch) -> None:
    path = tmp_path / "manifest.jsonl"
    rows = [
        {
            "dataset_index": index,
            "document_hash": f"hash-{index}",
            "window_offsets": {"1024:random:47": index},
        }
        for index in range(2)
    ]
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    def fail_stream(*args, **kwargs):
        raise AssertionError("a complete cached manifest must not be rescanned")

    monkeypatch.setattr("redundancy_data._stream_dataset", fail_stream)

    assert ensure_eval_manifest(
        object(),
        path,
        required_documents=2,
        document_len=1024,
        window_mode="random",
        seed=47,
    ) == rows


def test_smoke_configuration_overrides_normal_defaults() -> None:
    normal = TrainConfig()
    smoke = TrainConfig.smoke()
    assert normal.steps == 1000
    assert normal.document_len == 512
    assert normal.window_mode == "random"
    assert normal.decoder_no_redundancy_weight == 0.5
    assert smoke.steps == 5
    assert smoke.batch_size == 2
    assert smoke.document_len == 256
    assert smoke.missing_span_len == 16
    assert smoke.num_corruptions == 1
    assert smoke.group_size == 2
    assert smoke.max_redundancy_len == 16
    assert smoke.eval_examples == 16
    assert smoke.manifest_documents == 32
    assert smoke.window_mode == "first"
    assert smoke.decoder_no_redundancy_weight == 0.5


def test_legacy_resume_preserves_scoring_only_baseline() -> None:
    legacy_config = {
        key: value
        for key, value in TrainConfig().__dict__.items()
        if key != "decoder_no_redundancy_weight"
    }
    resumed = config_from_run_state({"config": legacy_config})
    assert resumed.decoder_no_redundancy_weight == 0.0

    current_config = dict(legacy_config, decoder_no_redundancy_weight=0.5)
    resumed_current = config_from_run_state({"config": current_config})
    assert resumed_current.decoder_no_redundancy_weight == 0.5


def test_top_k_can_be_disabled_for_on_policy_sampling() -> None:
    TrainConfig(redundancy_top_k=-1).validate()
    with pytest.raises(ValueError, match="must be -1"):
        TrainConfig(redundancy_top_k=0).validate()


def test_quartile_sampling_requires_four_training_and_probe_masks() -> None:
    TrainConfig(
        corruption_sampling="quartile",
        num_corruptions=4,
        online_eval_corruptions=4,
    ).validate()
    with pytest.raises(ValueError, match="requires four corruptions"):
        TrainConfig(
            corruption_sampling="quartile",
            num_corruptions=2,
            online_eval_corruptions=4,
        ).validate()
    with pytest.raises(ValueError, match="four online eval"):
        TrainConfig(
            corruption_sampling="quartile",
            num_corruptions=4,
            online_eval_corruptions=2,
        ).validate()


def test_evaluation_manifest_offset_is_explicit_and_nonnegative() -> None:
    assert parse_eval_args(["--manifest-offset", "100"]).manifest_offset == 100
    with pytest.raises(SystemExit):
        parse_eval_args(["--manifest-offset", "-1"])


def test_surface_balanced_config_is_the_last_full_run() -> None:
    config, resume = parse_args(
        ["--config", "configs/final_512x24.yaml"]
    )
    config.validate()

    assert resume is None
    assert config.steps == 1000
    assert config.batch_size == 16
    assert config.document_len == 512
    assert config.missing_span_len == config.max_redundancy_len == 24
    assert config.num_corruptions == 4
    assert config.group_size == 2
    assert config.writer_reward_mode == "uncovered_tokens"
    assert config.coverage_mode == "exact_or_surface"
    assert config.writer_advantage_mode == "mask_relative"
    assert config.corruption_sampling == "quartile"
    assert config.reward_mask_std_coefficient == 0.0
    assert config.lambda_max == 0.0
    assert config.online_eval_corruptions == 4
    assert config.manifest_documents >= 900
    assert config.log_all_rollouts_csv


def test_long_context_surface_balanced_config_is_the_final_scale_up() -> None:
    config, resume = parse_args(
        [
            "--config",
            "configs/final_1024x48.yaml",
        ]
    )
    config.validate()

    assert resume is None
    assert config.steps == 1000
    assert config.batch_size == 16
    assert config.document_len == 1024
    assert config.missing_span_len == config.max_redundancy_len == 48
    assert config.num_corruptions == 4
    assert config.group_size == 2
    assert config.writer_reward_mode == "uncovered_tokens"
    assert config.coverage_mode == "exact_or_surface"
    assert config.writer_advantage_mode == "mask_relative"
    assert config.corruption_sampling == "quartile"
    assert config.online_eval_corruptions == 4
    assert config.eval_corruptions == 4
    assert config.manifest_documents >= 900
    assert config.log_all_rollouts_csv


def test_local_logger_writes_inspectable_csv(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    logger = LocalLogger(str(tmp_path), TrainConfig())
    row = {
        "step": 3,
        "document": "example",
        "tokens": [1, 2, 3],
    }
    logger.rollout(row)
    logger.rollout(dict(row, step=4))

    with (tmp_path / "training_rollouts.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(item["step"]) for item in rows] == [3, 4]
    assert json.loads(rows[0]["tokens"]) == [1, 2, 3]


def test_local_logger_truncates_rows_beyond_resume_checkpoint(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    logger = LocalLogger(str(tmp_path), TrainConfig())
    for step in range(4):
        logger.metrics({"step": step, "reward": step / 10})
        logger.sample({"step": step, "redundancy": str(step)})
        logger.rollout(
            {
                "step": step,
                "completed_step": step + 1,
                "target": str(step),
            }
        )
    logger.metrics({"event": "heldout_probe", "step": 2, "delta": 0.1})
    logger.metrics({"event": "heldout_probe", "step": 4, "delta": 0.2})

    logger.prepare_resume(2)

    metric_rows = [
        json.loads(line)
        for line in (tmp_path / "train_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [
        (row.get("event", "train"), row["step"]) for row in metric_rows
    ] == [("train", 0), ("train", 1), ("heldout_probe", 2)]
    sample_rows = [
        json.loads(line)
        for line in (tmp_path / "redundancy_samples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert [row["step"] for row in sample_rows] == [0, 1]
    with (tmp_path / "training_rollouts.csv").open(
        encoding="utf-8", newline=""
    ) as handle:
        rollout_rows = list(csv.DictReader(handle))
    assert [int(row["completed_step"]) for row in rollout_rows] == [1, 2]


def test_evaluation_csv_preserves_predictions_and_nested_arrays(tmp_path) -> None:
    output = tmp_path / "evaluation.csv"
    write_rows_csv(
        [
            {
                "condition": "Learned redundancy",
                "target_text": "correct text",
                "reconstruction_text": "predicted text",
                "top1_tokens": [4, 5],
                "uncovered_token_accuracy": 0.5,
            }
        ],
        output,
    )

    with output.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["reconstruction_text"] == "predicted text"
    assert json.loads(row["top1_tokens"]) == [4, 5]
    assert float(row["uncovered_token_accuracy"]) == 0.5
