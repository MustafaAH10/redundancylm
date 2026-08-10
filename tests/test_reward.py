import pytest

from redundancy_utils import (
    compute_reward,
    group_advantages,
    mask_relative_advantages,
    normalized_surface,
    target_coverage_mask,
)


class _PieceTokenizer:
    pieces = {
        1: " printer",
        2: " check",
        3: " height",
        4: ".",
        10: "Printer",
        11: "Check",
        12: "Height",
    }

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.pieces[token] for token in tokens)


def test_reward_improves_with_redundancy_log_probability() -> None:
    low = compute_reward([[-3.0, -3.0]], [[-2.0, -2.0]], 8, 16, 0.0)
    high = compute_reward([[-1.0, -1.0]], [[-2.0, -2.0]], 8, 16, 0.0)
    assert high.reward > low.reward
    assert high.delta == pytest.approx(1.0)


def test_length_penalty_increases_with_redundancy_length() -> None:
    short = compute_reward([[-1.0]], [[-2.0]], 4, 16, 0.2)
    long = compute_reward([[-1.0]], [[-2.0]], 12, 16, 0.2)
    assert long.normalized_length_penalty > short.normalized_length_penalty
    assert long.reward < short.reward


def test_reward_clip_prevents_one_mask_from_dominating_group_reward() -> None:
    result = compute_reward(
        [[0.0], [-2.0], [-2.0], [-2.0]],
        [[-2.0], [-2.0], [-2.0], [-2.0]],
        16,
        24,
        0.0,
        delta_clip=0.5,
    )

    assert result.delta == pytest.approx(0.5)
    assert result.reward == pytest.approx(0.125)
    assert result.mask_deltas == pytest.approx([2.0, 0.0, 0.0, 0.0])


def test_reward_clip_must_be_positive() -> None:
    with pytest.raises(ValueError, match="delta_clip"):
        compute_reward([[-1.0]], [[-2.0]], 8, 16, 0.0, delta_clip=0.0)


def test_mask_std_penalty_prefers_balanced_quartile_gains() -> None:
    balanced = compute_reward(
        [[-0.75], [-0.75], [-0.75], [-0.75]],
        [[-1.0], [-1.0], [-1.0], [-1.0]],
        8,
        16,
        0.0,
        mask_std_coefficient=0.5,
    )
    concentrated = compute_reward(
        [[0.0], [-1.0], [-1.0], [-1.0]],
        [[-1.0], [-1.0], [-1.0], [-1.0]],
        8,
        16,
        0.0,
        mask_std_coefficient=0.5,
    )

    assert balanced.reward_delta == pytest.approx(0.25)
    assert concentrated.reward_delta == pytest.approx(0.25)
    assert balanced.reward_mask_std == pytest.approx(0.0)
    assert concentrated.reward_mask_std > 0
    assert concentrated.reward_balance_penalty > 0
    assert balanced.reward > concentrated.reward


def test_mask_std_coefficient_must_be_nonnegative() -> None:
    with pytest.raises(ValueError, match="mask_std_coefficient"):
        compute_reward(
            [[-1.0]],
            [[-2.0]],
            8,
            16,
            0.0,
            mask_std_coefficient=-0.1,
        )


def test_uncovered_reward_excludes_tokens_present_in_redundancy() -> None:
    result = compute_reward(
        [[-1.0, -1.5, -2.0]],
        [[-3.0, -2.0, -3.0]],
        2,
        4,
        0.0,
        target_tokens_by_mask=[[10, 20, 30]],
        redundancy_tokens=[10, 30],
        reward_mode="uncovered_tokens",
    )

    assert result.delta == pytest.approx(7 / 6)
    assert result.uncovered_delta == pytest.approx(0.5)
    assert result.reward_delta == pytest.approx(0.5)
    assert result.reward == pytest.approx(0.5)
    assert result.target_token_coverage == pytest.approx(2 / 3)
    assert result.uncovered_token_count == 1


def test_uncovered_reward_requires_aligned_target_tokens() -> None:
    with pytest.raises(ValueError, match="requires .*target"):
        compute_reward(
            [[-1.0]],
            [[-2.0]],
            1,
            4,
            0.0,
            reward_mode="uncovered_tokens",
        )


def test_surface_coverage_catches_camelcase_token_boundary_changes() -> None:
    tokenizer = _PieceTokenizer()
    assert normalized_surface("Printer_Check HEIGHT") == "printercheckheight"
    assert target_coverage_mask(
        tokenizer,
        [1, 2, 3, 4],
        [10, 11, 12],
        mode="exact_token",
    ) == [False, False, False, False]
    assert target_coverage_mask(
        tokenizer,
        [1, 2, 3, 4],
        [10, 11, 12],
        mode="exact_or_surface",
    ) == [True, True, True, False]


def test_uncovered_reward_accepts_explicit_surface_coverage_masks() -> None:
    result = compute_reward(
        [[-1.0, -1.5, -2.0]],
        [[-3.0, -2.0, -3.0]],
        2,
        4,
        0.0,
        coverage_masks_by_mask=[[True, True, False]],
        reward_mode="uncovered_tokens",
    )

    assert result.reward == pytest.approx(1.0)
    assert result.target_token_coverage == pytest.approx(2 / 3)
    assert result.uncovered_token_count == 1


def test_group_advantages_sum_to_zero() -> None:
    advantages, mean, std, clipped = group_advantages([1.0, 2.0, 7.0, 10.0])
    assert sum(advantages) == pytest.approx(0.0, abs=1e-8)
    assert mean == pytest.approx(5.0)
    assert std > 0
    assert clipped == 0


def test_mask_relative_advantages_equalize_quartile_magnitudes() -> None:
    advantages, mean_std, degenerate_masks, clipped = mask_relative_advantages(
        [
            [10.0, -0.1, -0.1, -0.1],
            [0.0, 0.1, 0.1, 0.1],
        ],
        reward_clip=0.5,
    )

    # Candidate 0 wins only Q1 and loses the other three equal-weight votes.
    assert advantages == pytest.approx([-0.5, 0.5])
    assert sum(advantages) == pytest.approx(0.0)
    assert mean_std > 0
    assert degenerate_masks == 0
    assert clipped == 0


def test_mask_relative_advantages_skip_split_votes() -> None:
    advantages, _, _, _ = mask_relative_advantages(
        [[1.0, 1.0, -1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]]
    )
    assert advantages == pytest.approx([0.0, 0.0])
