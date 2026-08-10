import json

import pytest

from eval import (
    add_nll_reductions,
    document_reduction_stats,
    factorial_effects,
    parse_args,
    reusable_factorial_rows,
    resolve_output_path,
)


def test_nll_reductions_use_the_matching_decoder_baseline() -> None:
    common = {
        "document_hash": "abc",
        "deletion_length": 24,
        "deletion_start": 100,
    }
    rows = [
        {
            **common,
            "decoder_role": "trained",
            "condition": "No redundancy",
            "nll": 3.0,
        },
        {
            **common,
            "decoder_role": "trained",
            "condition": "Learned redundancy",
            "nll": 2.5,
        },
        {
            **common,
            "decoder_role": "frozen",
            "condition": "Frozen decoder / no redundancy",
            "nll": 4.0,
        },
        {
            **common,
            "decoder_role": "frozen",
            "condition": "Frozen decoder / learned redundancy",
            "nll": 3.8,
        },
    ]

    add_nll_reductions(rows)

    assert [row["nll_reduction"] for row in rows] == pytest.approx(
        [0.0, 0.5, 0.0, 0.2]
    )


def test_covered_and_uncovered_token_metrics_use_matching_baseline() -> None:
    common = {
        "document_hash": "abc",
        "deletion_length": 3,
        "deletion_start": 100,
        "decoder_role": "trained",
        "target_tokens": [10, 20, 30],
    }
    rows = [
        {
            **common,
            "condition": "No redundancy",
            "nll": 2.0,
            "target_logprobs": [-1.0, -2.0, -3.0],
            "top1_tokens": [10, 0, 0],
            "redundancy_coverage_mask": [False, False, False],
            "surface_coverage_mask": [False, False, False],
        },
        {
            **common,
            "condition": "Learned redundancy",
            "nll": 1.5,
            "target_logprobs": [-0.5, -1.5, -2.0],
            "top1_tokens": [10, 20, 0],
            "redundancy_coverage_mask": [True, False, True],
            "surface_coverage_mask": [True, True, True],
        },
    ]

    add_nll_reductions(rows)
    learned = rows[1]

    assert learned["target_token_coverage"] == pytest.approx(2 / 3)
    assert learned["covered_token_delta_nll"] == pytest.approx(0.75)
    assert learned["uncovered_token_delta_nll"] == pytest.approx(0.5)
    assert learned["covered_token_accuracy"] == pytest.approx(0.5)
    assert learned["uncovered_token_accuracy"] == pytest.approx(1.0)
    assert learned["surface_target_token_coverage"] == pytest.approx(1.0)
    assert learned["surface_covered_token_delta_nll"] == pytest.approx(2 / 3)
    assert learned["surface_uncovered_token_delta_nll"] is None


def test_document_reduction_stats_average_masks_before_counting_documents() -> None:
    rows = [
        {"document_hash": "a", "nll_reduction": 1.0},
        {"document_hash": "a", "nll_reduction": -1.0},
        {"document_hash": "b", "nll_reduction": 0.4},
        {"document_hash": "b", "nll_reduction": 0.2},
    ]

    stats = document_reduction_stats(rows)

    assert stats["documents"] == 2
    assert stats["mean"] == pytest.approx(0.15)
    assert stats["median"] == pytest.approx(0.15)
    assert stats["helped_fraction"] == pytest.approx(0.5)


def test_eval_directory_output_gets_a_jsonl_filename(tmp_path) -> None:
    assert resolve_output_path(str(tmp_path)) == tmp_path / "eval_results.jsonl"


def test_eval_protocol_can_be_pinned_for_matched_run_comparisons() -> None:
    args = parse_args(
        [
            "--eval-seed",
            "47",
            "--corruption-sampling",
            "random",
        ]
    )

    assert args.eval_seed == 47
    assert args.corruption_sampling == "random"


def test_writer_decoder_factorial_decomposes_finetuning_effects() -> None:
    nll_by_condition = {
        "Trained decoder / no redundancy": 2.0,
        "Base writer + trained decoder": 1.9,
        "Learned writer + trained decoder": 1.7,
        "Base decoder / no redundancy": 3.0,
        "Base writer + base decoder": 2.8,
        "Learned writer + base decoder": 2.6,
    }
    rows = [
        {
            "document_hash": "doc",
            "deletion_length": 24,
            "deletion_start": 100,
            "condition": condition,
            "nll": nll,
        }
        for condition, nll in nll_by_condition.items()
    ]

    effects = factorial_effects(rows)

    assert effects[
        "writer_finetuning_gain_with_trained_decoder"
    ]["mean_nll_improvement"] == pytest.approx(0.2)
    assert effects[
        "writer_finetuning_gain_with_base_decoder"
    ]["mean_nll_improvement"] == pytest.approx(0.2)
    assert effects[
        "decoder_finetuning_gain_without_redundancy"
    ]["mean_nll_improvement"] == pytest.approx(1.0)
    assert effects[
        "writer_decoder_interaction"
    ]["mean_nll_improvement"] == pytest.approx(0.0)
    assert effects[
        "end_to_end_finetuning_gain"
    ]["mean_nll_improvement"] == pytest.approx(1.1)


def test_factorial_eval_mode_is_explicit() -> None:
    args = parse_args(["--writer-decoder-factorial"])

    assert args.writer_decoder_factorial is True


def test_factorial_can_reuse_four_standard_eval_cells(tmp_path) -> None:
    state = tmp_path / "run_state.json"
    state.write_text("{}\n", encoding="utf-8")
    raw = tmp_path / "standard.jsonl"
    source_names = [
        ("trained", "No redundancy"),
        ("trained", "Learned redundancy"),
        ("frozen", "Frozen decoder / no redundancy"),
        ("frozen", "Frozen decoder / learned redundancy"),
    ]
    with raw.open("w", encoding="utf-8") as handle:
        for decoder_role, condition in source_names:
            handle.write(
                json.dumps(
                    {
                        "decoder_role": decoder_role,
                        "condition": condition,
                        "document_hash": "doc",
                    }
                )
                + "\n"
            )
    raw.with_name("standard_summary.json").write_text(
        json.dumps(
            {
                "run_state": str(state),
                "examples": 1,
                "corruptions_per_document": 1,
            }
        ),
        encoding="utf-8",
    )

    rows = reusable_factorial_rows(
        raw,
        state_path=state,
        tokenizer=object(),
        tokenizer_sha256="legacy-summary-has-no-fingerprint",
    )

    assert {row["condition"] for row in rows} == {
        "Trained decoder / no redundancy",
        "Learned writer + trained decoder",
        "Base decoder / no redundancy",
        "Learned writer + base decoder",
    }
