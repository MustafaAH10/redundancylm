import numpy as np

from redundancy_utils import (
    CorruptionMask,
    apply_corruption,
    build_ce_arrays,
    build_rl_arrays,
    corrupt_with_shared_masks,
    nonthinking_chat_prompt_tokens,
    normal_completion_tokens,
    random_redundancy_tokens,
    sample_corruption_masks,
    sample_stratified_corruption_masks,
    select_topk_surprisal_tokens,
)


class _ChatTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": ""}]
        assert kwargs == {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        return [101, 102, 103, 104]

    @staticmethod
    def convert_tokens_to_ids(token):
        assert token == "<|im_end|>"
        return 102


def test_contiguous_deletion_produces_exact_target_and_removes_it() -> None:
    document = list(range(100))
    marker = [1000, 1001]
    corruption = apply_corruption(document, CorruptionMask(20, 7), marker)

    assert corruption.target_tokens == list(range(20, 27))
    assert corruption.damaged_tokens == document[:20] + marker + document[27:]
    assert not all(token in corruption.damaged_tokens for token in corruption.target_tokens)


def test_corruption_positions_obey_boundaries() -> None:
    masks = sample_corruption_masks(256, 16, 40, seed=42)
    assert all(mask.start >= 8 for mask in masks)
    assert all(mask.end <= 248 for mask in masks)
    assert all(mask.length == 16 for mask in masks)


def test_stratified_corruptions_cover_each_position_quartile() -> None:
    masks = sample_stratified_corruption_masks(512, 24, seed=42)
    quartiles = [
        min(4, int(4 * ((mask.start + mask.end) / 2) / 512) + 1)
        for mask in masks
    ]

    assert quartiles == [1, 2, 3, 4]
    assert all(mask.start >= 8 and mask.end <= 504 for mask in masks)


def test_identical_masks_are_reused_across_candidates() -> None:
    document = list(range(100))
    masks = sample_corruption_masks(100, 8, 2, seed=7)
    groups = corrupt_with_shared_masks(document, masks, [999], group_size=4)

    assert [[item.mask for item in group] for group in groups] == [masks] * 4
    assert all(group is groups[0] for group in groups)


def test_target_loss_masks_align_after_shift() -> None:
    arrays = build_ce_arrays([10, 11, 12], [20, 21], train_target=True)

    assert arrays.model_input == [10, 11, 12, 20]
    np.testing.assert_array_equal(arrays.target_tokens, [11, 12, 20, 21])
    np.testing.assert_array_equal(arrays.weights, [0, 0, 1, 1])
    assert arrays.target_start == 2
    assert arrays.target_length == 2


def test_baseline_datum_has_no_gradient_weights() -> None:
    arrays = build_ce_arrays([10, 11, 12], [20, 21], train_target=False)
    assert np.count_nonzero(arrays.weights) == 0


def test_weighted_no_redundancy_datum_has_fractional_target_weights() -> None:
    arrays = build_ce_arrays(
        [10, 11, 12],
        [20, 21],
        train_target=True,
        target_weight=0.5,
    )
    np.testing.assert_array_equal(arrays.weights, [0, 0, 0.5, 0.5])


def test_rl_prompt_has_zero_advantage_and_completion_is_aligned() -> None:
    arrays = build_rl_arrays([10, 11, 12], [20, 21], [-0.3, -0.7], 1.5)
    np.testing.assert_array_equal(arrays.target_tokens, [11, 12, 20, 21])
    np.testing.assert_allclose(arrays.logprobs, [0.0, 0.0, -0.3, -0.7])
    np.testing.assert_allclose(arrays.advantages, [0.0, 0.0, 1.5, 1.5])


def test_random_redundancy_excludes_special_tokens() -> None:
    tokens = random_redundancy_tokens(50, 500, [0, 1, 2, 49], seed=42)
    assert not set(tokens).intersection({0, 1, 2, 49})


def test_generated_completion_strips_only_trailing_terminators() -> None:
    assert normal_completion_tokens(
        [10, 11, 99, 98],
        special_token_ids=[98, 99, 100],
        terminal_token_ids=[98, 99],
    ) == [10, 11]

    with np.testing.assert_raises_regex(ValueError, "non-terminal"):
        normal_completion_tokens(
            [10, 100, 11, 99],
            special_token_ids=[98, 99, 100],
            terminal_token_ids=[98, 99],
        )


def test_nonthinking_chat_wrapper_preserves_token_native_content() -> None:
    tokenizer = _ChatTokenizer()
    assert nonthinking_chat_prompt_tokens(tokenizer, [7, 8, 9]) == [
        101,
        7,
        8,
        9,
        102,
        103,
        104,
    ]


def test_topk_surprisal_selection_preserves_document_order() -> None:
    selected = select_topk_surprisal_tokens(
        [10, 11, 12, 13, 14],
        [None, -1.0, -5.0, -2.0, -4.0],
        3,
    )
    assert selected == [12, 13, 14]
