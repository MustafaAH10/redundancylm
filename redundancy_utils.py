"""Deterministic, local RedundancyLM mechanics.

This module deliberately has no Tinker or dataset dependency.  It owns the
parts where leakage and token alignment bugs are most likely: corruption,
shifted loss masks, reward calculation, and evaluation bookkeeping.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random
import unicodedata

import numpy as np


MISSING_MARKER = "\n\n<<< ONE CONTIGUOUS SECTION WAS DELETED >>>\n\n"

REDUNDANCY_PREFIX = """You are an error-correcting encoder.

Read the document and produce a short sequence of ordinary vocabulary
tokens containing redundancy that helps another language model recover
an unknown section if part of the document is later deleted.

You do not know which section will be deleted.

Preserve useful names, numbers, facts, and wording compactly. This is
not a binary checksum calculation.

Output only the redundancy tokens, without a label or explanation.

DOCUMENT:
"""
REDUNDANCY_SUFFIX = ""

DECODER_WITH_REDUNDANCY_PREFIX = """A contiguous section of the document below was deleted.

Use the redundancy tokens and the surviving document to reconstruct
the missing section exactly.

Output only the missing text. Do not explain your answer.

REDUNDANCY:
"""
DECODER_WITH_REDUNDANCY_MIDDLE = "\n\nDAMAGED DOCUMENT:\n"
DECODER_NO_REDUNDANCY_PREFIX = """A contiguous section of the document below was deleted.

Use the surviving document to reconstruct the missing section
exactly.

Output only the missing text. Do not explain your answer.

DAMAGED DOCUMENT:
"""
DECODER_SUFFIX = "\n\nMISSING SECTION:\n"

SUMMARY_PREFIX = """Read the intact document below. Produce a very short semantic summary
that preserves information useful for reconstructing any unknown section that
might later be deleted. Output only the summary.

DOCUMENT:
"""
SUMMARY_SUFFIX = "\n\nSHORT SUMMARY:\n"

DELETION_AWARE_PREFIX = """You are an upper-bound encoder. The intact document below marks the
section that will later be deleted. Produce a short sequence of redundancy tokens
that best helps recover that exact section. Output only the redundancy tokens.

DOCUMENT:
"""
TARGET_OPEN = "\n<<< FUTURE DELETION START >>>\n"
TARGET_CLOSE = "\n<<< FUTURE DELETION END >>>\n"
DELETION_AWARE_SUFFIX = "\n\nREDUNDANCY:\n"


@dataclass(frozen=True)
class CorruptionMask:
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


@dataclass(frozen=True)
class Corruption:
    mask: CorruptionMask
    damaged_tokens: list[int]
    target_tokens: list[int]


@dataclass(frozen=True)
class DatumArrays:
    """Arrays for a next-token Datum plus the exact target logprob slice."""

    model_input: list[int]
    target_tokens: np.ndarray
    weights: np.ndarray
    target_start: int
    target_length: int


@dataclass(frozen=True)
class RlDatumArrays:
    model_input: list[int]
    target_tokens: np.ndarray
    logprobs: np.ndarray
    advantages: np.ndarray


@dataclass(frozen=True)
class RewardResult:
    reward: float
    reward_delta: float
    reward_mask_std: float
    reward_balance_penalty: float
    delta: float
    with_redundancy_nll: float
    without_redundancy_nll: float
    normalized_length_penalty: float
    mask_deltas: list[float]
    reward_mask_deltas: list[float]
    uncovered_delta: float | None
    uncovered_mask_deltas: list[float] | None
    target_token_coverage: float | None
    uncovered_token_count: int | None


def encode_no_special(tokenizer: object, text: str) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]


def tokenizer_fingerprint(tokenizer: object) -> str:
    """Hash vocabulary, special IDs, and representative encoding behavior."""
    digest = hashlib.sha256()
    vocab = tokenizer.get_vocab()  # type: ignore[attr-defined]
    for token, token_id in sorted(
        vocab.items(), key=lambda item: (int(item[1]), str(item[0]))
    ):
        encoded_token = str(token).encode("utf-8")
        digest.update(int(token_id).to_bytes(8, "big", signed=True))
        digest.update(len(encoded_token).to_bytes(8, "big"))
        digest.update(encoded_token)
    special_ids = list(tokenizer.all_special_ids)  # type: ignore[attr-defined]
    digest.update(json.dumps(special_ids, separators=(",", ":")).encode())
    probes = (
        "A contiguous section was deleted. <MISSING_SECTION>",
        "printer must check the height",
        "PrinterCheckHeight",
        "中文 العربية café naïve",
        "123.45% — punctuation! 🚀",
    )
    for probe in probes:
        token_ids = tokenizer.encode(probe, add_special_tokens=False)  # type: ignore[attr-defined]
        digest.update(json.dumps(list(token_ids), separators=(",", ":")).encode())
    return digest.hexdigest()


def normalized_surface(text: str) -> str:
    """Collapse case and separators so camel-case concatenation cannot hide words."""
    return "".join(character for character in text.casefold() if character.isalnum())


def target_coverage_mask(
    tokenizer: object,
    target_tokens: Sequence[int],
    redundancy_tokens: Sequence[int],
    *,
    mode: str = "exact_token",
) -> list[bool]:
    """Mark target positions whose identity or visible surface occurs in redundancy."""
    if mode not in {"exact_token", "exact_or_surface"}:
        raise ValueError("coverage mode must be exact_token or exact_or_surface")
    redundancy_ids = set(redundancy_tokens)
    exact = [token in redundancy_ids for token in target_tokens]
    if mode == "exact_token":
        return exact
    redundancy_text = tokenizer.decode(list(redundancy_tokens))  # type: ignore[attr-defined]
    redundancy_surface = normalized_surface(redundancy_text)
    result = []
    for token, is_exact in zip(target_tokens, exact, strict=True):
        token_text = tokenizer.decode([token])  # type: ignore[attr-defined]
        token_surface = normalized_surface(token_text)
        # Exact IDs retain punctuation and one-character symbols. Surface matching
        # begins at two characters to avoid declaring most spans covered by "a".
        surface_match = (
            len(token_surface) >= 2 and token_surface in redundancy_surface
        )
        result.append(is_exact or surface_match)
    return result


def nonthinking_chat_prompt_tokens(
    tokenizer: object, content_tokens: Sequence[int]
) -> list[int]:
    """Wrap token-native content in Qwen's non-thinking chat generation prompt."""
    cached = getattr(tokenizer, "_redundancylm_nonthinking_chat_wrapper", None)
    if cached is None:
        wrapper = list(
            tokenizer.apply_chat_template(  # type: ignore[attr-defined]
                [{"role": "user", "content": ""}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")  # type: ignore[attr-defined]
        if not isinstance(im_end_id, int) or im_end_id not in wrapper:
            raise ValueError(
                "RedundancyLM currently requires a Qwen chat template containing "
                "<|im_end|>"
            )
        insertion = wrapper.index(im_end_id)
        cached = (tuple(wrapper[:insertion]), tuple(wrapper[insertion:]))
        setattr(tokenizer, "_redundancylm_nonthinking_chat_wrapper", cached)
    prefix, suffix = cached
    result = list(prefix) + list(content_tokens) + list(suffix)
    assert result
    return result


def normal_completion_tokens(
    tokens: Sequence[int],
    *,
    special_token_ids: Sequence[int],
    terminal_token_ids: Sequence[int],
) -> list[int]:
    """Remove generated EOS/padding terminators and reject other control tokens."""
    result = list(tokens)
    terminal = set(terminal_token_ids)
    while result and result[-1] in terminal:
        result.pop()
    if not result:
        raise ValueError("sample contained no normal vocabulary tokens")
    unexpected = set(result).intersection(special_token_ids)
    if unexpected:
        raise ValueError(
            f"sample contained non-terminal special token ids: {sorted(unexpected)}"
        )
    return result


def redundancy_prompt_tokens(tokenizer: object, document_tokens: Sequence[int]) -> list[int]:
    content = (
        encode_no_special(tokenizer, REDUNDANCY_PREFIX)
        + list(document_tokens)
        + encode_no_special(tokenizer, REDUNDANCY_SUFFIX)
    )
    return nonthinking_chat_prompt_tokens(tokenizer, content)


def decoder_prompt_tokens(
    tokenizer: object,
    damaged_tokens: Sequence[int],
    redundancy_tokens: Sequence[int] | None,
) -> list[int]:
    if redundancy_tokens is None:
        content = (
            encode_no_special(tokenizer, DECODER_NO_REDUNDANCY_PREFIX)
            + list(damaged_tokens)
            + encode_no_special(tokenizer, DECODER_SUFFIX)
        )
    else:
        content = (
            encode_no_special(tokenizer, DECODER_WITH_REDUNDANCY_PREFIX)
            + list(redundancy_tokens)
            + encode_no_special(tokenizer, DECODER_WITH_REDUNDANCY_MIDDLE)
            + list(damaged_tokens)
            + encode_no_special(tokenizer, DECODER_SUFFIX)
        )
    return nonthinking_chat_prompt_tokens(tokenizer, content)


def summary_prompt_tokens(tokenizer: object, document_tokens: Sequence[int]) -> list[int]:
    content = (
        encode_no_special(tokenizer, SUMMARY_PREFIX)
        + list(document_tokens)
        + encode_no_special(tokenizer, SUMMARY_SUFFIX)
    )
    return nonthinking_chat_prompt_tokens(tokenizer, content)


def deletion_aware_prompt_tokens(
    tokenizer: object, document_tokens: Sequence[int], mask: CorruptionMask
) -> list[int]:
    content = (
        encode_no_special(tokenizer, DELETION_AWARE_PREFIX)
        + list(document_tokens[: mask.start])
        + encode_no_special(tokenizer, TARGET_OPEN)
        + list(document_tokens[mask.start : mask.end])
        + encode_no_special(tokenizer, TARGET_CLOSE)
        + list(document_tokens[mask.end :])
        + encode_no_special(tokenizer, DELETION_AWARE_SUFFIX)
    )
    return nonthinking_chat_prompt_tokens(tokenizer, content)


def sample_corruption_masks(
    document_length: int,
    missing_span_len: int,
    num_corruptions: int,
    seed: int,
    boundary: int = 8,
) -> list[CorruptionMask]:
    """Sample valid masks once; callers reuse this list for every candidate."""
    if missing_span_len <= 0:
        raise ValueError("missing_span_len must be positive")
    first_start = boundary
    last_start = document_length - boundary - missing_span_len
    if last_start < first_start:
        raise ValueError(
            f"document length {document_length} cannot fit a {missing_span_len}-token "
            f"span with {boundary}-token boundaries"
        )
    starts = list(range(first_start, last_start + 1))
    rng = random.Random(seed)
    if num_corruptions <= len(starts):
        chosen = rng.sample(starts, num_corruptions)
    else:
        chosen = [rng.choice(starts) for _ in range(num_corruptions)]
    masks = [CorruptionMask(start=s, length=missing_span_len) for s in chosen]
    assert all(m.start >= boundary for m in masks)
    assert all(m.end <= document_length - boundary for m in masks)
    return masks


def sample_stratified_corruption_masks(
    document_length: int,
    missing_span_len: int,
    seed: int,
    boundary: int = 8,
) -> list[CorruptionMask]:
    """Choose one valid deletion midpoint from each document-position quartile."""
    candidates = [
        CorruptionMask(start=start, length=missing_span_len)
        for start in range(
            boundary,
            document_length - boundary - missing_span_len + 1,
        )
    ]
    if not candidates:
        raise ValueError(
            f"document length {document_length} cannot fit a {missing_span_len}-token "
            f"span with {boundary}-token boundaries"
        )
    by_quartile: list[list[CorruptionMask]] = [[], [], [], []]
    for mask in candidates:
        midpoint = (mask.start + mask.end) / 2
        quartile = min(3, int(4 * midpoint / document_length))
        by_quartile[quartile].append(mask)
    if any(not group for group in by_quartile):
        raise ValueError("valid corruption positions do not cover all four quartiles")
    rng = random.Random(seed)
    result = [rng.choice(group) for group in by_quartile]
    assert len(result) == 4
    assert len({mask.start for mask in result}) == 4
    return result


def apply_corruption(
    document_tokens: Sequence[int],
    mask: CorruptionMask,
    marker_tokens: Sequence[int],
) -> Corruption:
    if not (0 <= mask.start < mask.end <= len(document_tokens)):
        raise ValueError(f"invalid corruption mask: {mask}")
    target = list(document_tokens[mask.start : mask.end])
    if not target:
        raise ValueError("corruption target is empty")
    damaged = (
        list(document_tokens[: mask.start])
        + list(marker_tokens)
        + list(document_tokens[mask.end :])
    )
    assert damaged[: mask.start] == list(document_tokens[: mask.start])
    assert damaged[mask.start + len(marker_tokens) :] == list(document_tokens[mask.end :])
    return Corruption(mask=mask, damaged_tokens=damaged, target_tokens=target)


def corrupt_with_shared_masks(
    document_tokens: Sequence[int],
    masks: Sequence[CorruptionMask],
    marker_tokens: Sequence[int],
    group_size: int,
) -> list[list[Corruption]]:
    """Materialize candidate rows while guaranteeing identical mask objects."""
    shared = [apply_corruption(document_tokens, m, marker_tokens) for m in masks]
    groups = [shared for _ in range(group_size)]
    assert all([c.mask for c in row] == list(masks) for row in groups)
    return groups


def build_ce_arrays(
    prompt_tokens: Sequence[int],
    target_tokens: Sequence[int],
    *,
    train_target: bool,
    target_weight: float = 1.0,
) -> DatumArrays:
    """Build shifted CE arrays; prompt has zero weight and target is configurable."""
    if not prompt_tokens:
        raise ValueError("prompt must not be empty")
    if not target_tokens:
        raise ValueError("target must not be empty")
    if target_weight < 0:
        raise ValueError("target_weight must be nonnegative")
    effective_weight = target_weight if train_target else 0.0
    joined = list(prompt_tokens) + list(target_tokens)
    unshifted_weights = [0.0] * len(prompt_tokens) + [
        effective_weight
    ] * len(target_tokens)
    model_input = joined[:-1]
    shifted_targets = np.asarray(joined[1:], dtype=np.int64)
    shifted_weights = np.asarray(unshifted_weights[1:], dtype=np.float32)
    target_start = len(prompt_tokens) - 1
    assert len(model_input) == shifted_targets.shape[0] == shifted_weights.shape[0]
    assert target_start >= 0
    assert target_start + len(target_tokens) == len(model_input)
    assert np.all(shifted_weights[:target_start] == 0)
    assert np.all(shifted_weights[target_start:] == effective_weight)
    return DatumArrays(
        model_input=model_input,
        target_tokens=shifted_targets,
        weights=shifted_weights,
        target_start=target_start,
        target_length=len(target_tokens),
    )


def select_topk_surprisal_tokens(
    document_tokens: Sequence[int],
    prompt_logprobs: Sequence[float | None],
    k: int,
) -> list[int]:
    """Select lowest-log-probability document positions, preserving source order."""
    if k <= 0:
        raise ValueError("k must be positive")
    if len(document_tokens) != len(prompt_logprobs):
        raise ValueError("one prompt log probability is required per document token")
    scored = [
        (index, float(logprob))
        for index, logprob in enumerate(prompt_logprobs)
        if logprob is not None and math.isfinite(float(logprob))
    ]
    if len(scored) < k:
        raise ValueError(
            f"only {len(scored)} document tokens have finite log probabilities; "
            f"cannot select {k}"
        )
    selected_indices = sorted(
        index for index, _ in sorted(scored, key=lambda item: (item[1], item[0]))[:k]
    )
    result = [int(document_tokens[index]) for index in selected_indices]
    assert len(result) == k
    return result


def target_logprobs(logprobs: Sequence[float], arrays: DatumArrays) -> np.ndarray:
    values = np.asarray(logprobs, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError(
            f"expected one-dimensional logprobs, received shape {values.shape}"
        )
    if values.shape[0] != len(arrays.model_input):
        raise ValueError(
            "Tinker returned a logprob array with unexpected length: "
            f"received={values.shape[0]}, model_input={len(arrays.model_input)}, "
            f"target_start={arrays.target_start}, "
            f"target_length={arrays.target_length}"
        )
    result = values[arrays.target_start : arrays.target_start + arrays.target_length]
    assert result.shape == (arrays.target_length,)
    assert np.all(np.isfinite(result))
    return result


def build_rl_arrays(
    prompt_tokens: Sequence[int],
    sampled_tokens: Sequence[int],
    rollout_logprobs: Sequence[float],
    advantage: float,
) -> RlDatumArrays:
    if not prompt_tokens or not sampled_tokens:
        raise ValueError("RL prompt and sampled completion must not be empty")
    if len(sampled_tokens) != len(rollout_logprobs):
        raise ValueError("one rollout log probability is required per sampled token")
    joined = list(prompt_tokens) + list(sampled_tokens)
    model_input = joined[:-1]
    target_tokens = np.asarray(joined[1:], dtype=np.int64)
    observation_length = len(prompt_tokens) - 1
    logprobs = np.asarray(
        [0.0] * observation_length + list(rollout_logprobs), dtype=np.float32
    )
    advantages = np.asarray(
        [0.0] * observation_length + [advantage] * len(sampled_tokens),
        dtype=np.float32,
    )
    assert len(model_input) == target_tokens.shape[0]
    assert target_tokens.shape == logprobs.shape == advantages.shape
    assert np.all(advantages[:observation_length] == 0.0)
    assert np.all(logprobs[:observation_length] == 0.0)
    return RlDatumArrays(model_input, target_tokens, logprobs, advantages)


def length_penalty_coefficient(
    step: int, lambda_init: float, lambda_max: float, warmup_steps: int
) -> float:
    if warmup_steps <= 0:
        return lambda_max
    progress = min(1.0, max(0.0, step / warmup_steps))
    return lambda_init + (lambda_max - lambda_init) * progress


def compute_reward(
    with_redundancy_logprobs: Sequence[Sequence[float]],
    without_redundancy_logprobs: Sequence[Sequence[float]],
    redundancy_length: int,
    max_redundancy_length: int,
    lambda_coefficient: float,
    *,
    delta_clip: float | None = None,
    target_tokens_by_mask: Sequence[Sequence[int]] | None = None,
    redundancy_tokens: Sequence[int] | None = None,
    coverage_masks_by_mask: Sequence[Sequence[bool]] | None = None,
    reward_mode: str = "all_tokens",
    mask_std_coefficient: float = 0.0,
) -> RewardResult:
    if reward_mode not in {"all_tokens", "uncovered_tokens"}:
        raise ValueError("reward_mode must be all_tokens or uncovered_tokens")
    if len(with_redundancy_logprobs) != len(without_redundancy_logprobs):
        raise ValueError("with/without redundancy must use the same corruption masks")
    if not with_redundancy_logprobs:
        raise ValueError("at least one corruption is required")
    if target_tokens_by_mask is not None and len(target_tokens_by_mask) != len(
        with_redundancy_logprobs
    ):
        raise ValueError("target tokens must align with corruption masks")
    if coverage_masks_by_mask is not None and len(coverage_masks_by_mask) != len(
        with_redundancy_logprobs
    ):
        raise ValueError("coverage masks must align with corruption masks")
    if reward_mode == "uncovered_tokens" and (
        coverage_masks_by_mask is None
        and (target_tokens_by_mask is None or redundancy_tokens is None)
    ):
        raise ValueError(
            "uncovered-token reward requires coverage masks or target and "
            "redundancy tokens"
        )
    if mask_std_coefficient < 0:
        raise ValueError("mask_std_coefficient must be nonnegative")
    deltas: list[float] = []
    uncovered_deltas: list[float] = []
    with_nlls: list[float] = []
    without_nlls: list[float] = []
    covered_count = 0
    target_count = 0
    redundancy_ids = set(redundancy_tokens or [])
    rows = zip(
        with_redundancy_logprobs,
        without_redundancy_logprobs,
        target_tokens_by_mask
        if target_tokens_by_mask is not None
        else [None] * len(with_redundancy_logprobs),
        coverage_masks_by_mask
        if coverage_masks_by_mask is not None
        else [None] * len(with_redundancy_logprobs),
        strict=True,
    )
    for with_values, without_values, target_tokens, coverage_mask in rows:
        with_array = np.asarray(with_values, dtype=np.float64)
        without_array = np.asarray(without_values, dtype=np.float64)
        if with_array.shape != without_array.shape or with_array.size == 0:
            raise ValueError("mask-specific logprob arrays must have equal nonzero shapes")
        if target_tokens is not None and len(target_tokens) != with_array.size:
            raise ValueError("target tokens and log probabilities must align")
        if coverage_mask is not None and len(coverage_mask) != with_array.size:
            raise ValueError("coverage masks and log probabilities must align")
        with_mean = float(with_array.mean())
        without_mean = float(without_array.mean())
        deltas.append(with_mean - without_mean)
        with_nlls.append(-with_mean)
        without_nlls.append(-without_mean)
        if coverage_mask is not None or target_tokens is not None:
            covered = (
                np.asarray(coverage_mask, dtype=np.bool_)
                if coverage_mask is not None
                else np.asarray(
                    [
                        token in redundancy_ids
                        for token in (
                            target_tokens
                            if target_tokens is not None
                            else []
                        )
                    ],
                    dtype=np.bool_,
                )
            )
            covered_count += int(covered.sum())
            target_count += int(covered.size)
            uncovered = ~covered
            uncovered_deltas.append(
                float((with_array[uncovered] - without_array[uncovered]).mean())
                if np.any(uncovered)
                else 0.0
            )
    delta = float(np.mean(deltas))
    reward_mask_deltas = (
        uncovered_deltas if reward_mode == "uncovered_tokens" else deltas
    )
    if delta_clip is not None:
        if delta_clip <= 0:
            raise ValueError("delta_clip must be positive or null")
        objective_mask_deltas = np.clip(
            reward_mask_deltas, -delta_clip, delta_clip
        )
    else:
        objective_mask_deltas = np.asarray(
            reward_mask_deltas, dtype=np.float64
        )
    clipped_reward_delta = float(np.mean(objective_mask_deltas))
    reward_mask_std = float(np.std(objective_mask_deltas))
    reward_balance_penalty = mask_std_coefficient * reward_mask_std
    normalized_penalty = lambda_coefficient * redundancy_length / max(1, max_redundancy_length)
    return RewardResult(
        reward=(
            clipped_reward_delta
            - reward_balance_penalty
            - normalized_penalty
        ),
        reward_delta=clipped_reward_delta,
        reward_mask_std=reward_mask_std,
        reward_balance_penalty=reward_balance_penalty,
        delta=delta,
        with_redundancy_nll=float(np.mean(with_nlls)),
        without_redundancy_nll=float(np.mean(without_nlls)),
        normalized_length_penalty=normalized_penalty,
        mask_deltas=deltas,
        reward_mask_deltas=reward_mask_deltas,
        uncovered_delta=(
            float(np.mean(uncovered_deltas)) if uncovered_deltas else None
        ),
        uncovered_mask_deltas=uncovered_deltas or None,
        target_token_coverage=(
            covered_count / target_count if target_count else None
        ),
        uncovered_token_count=(
            target_count - covered_count if target_count else None
        ),
    )


def group_advantages(
    rewards: Sequence[float],
    *,
    normalize: bool = True,
    epsilon: float = 1e-6,
    clip: float | None = 5.0,
) -> tuple[list[float], float, float, int]:
    values = np.asarray(rewards, dtype=np.float64)
    if values.size < 2:
        raise ValueError("group-relative advantages need at least two rewards")
    mean = float(values.mean())
    std = float(values.std())
    advantages = values - mean
    if normalize and std > epsilon:
        advantages = advantages / std
    clipped = 0
    if clip is not None:
        clipped = int(np.sum(np.abs(advantages) > clip))
        advantages = np.clip(advantages, -clip, clip)
        # Clipping can move the mean for groups larger than two; recenter.
        advantages -= advantages.mean()
    assert abs(float(advantages.sum())) < 1e-6 * len(advantages) + 1e-8
    return advantages.astype(float).tolist(), mean, std, clipped


def mask_relative_advantages(
    rewards_by_candidate: Sequence[Sequence[float]],
    *,
    reward_clip: float | None = None,
    normalize: bool = True,
    epsilon: float = 1e-6,
    advantage_clip: float | None = 5.0,
) -> tuple[list[float], float, int, int]:
    """Center candidates separately per mask, then average equal-weight votes."""
    values = np.asarray(rewards_by_candidate, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(
            "mask-relative advantages require at least two candidates and one mask"
        )
    if reward_clip is not None:
        if reward_clip <= 0:
            raise ValueError("reward_clip must be positive or null")
        values = np.clip(values, -reward_clip, reward_clip)
    per_mask_advantages = []
    mask_stds = []
    degenerate_masks = 0
    clipped_total = 0
    for mask_index in range(values.shape[1]):
        advantages, _, std, clipped = group_advantages(
            values[:, mask_index],
            normalize=normalize,
            epsilon=epsilon,
            clip=advantage_clip,
        )
        per_mask_advantages.append(advantages)
        mask_stds.append(std)
        clipped_total += clipped
        if std <= epsilon:
            degenerate_masks += 1
    candidate_advantages = np.asarray(per_mask_advantages, dtype=np.float64).mean(
        axis=0
    )
    assert candidate_advantages.shape == (values.shape[0],)
    assert abs(float(candidate_advantages.sum())) < 1e-6 * values.shape[0] + 1e-8
    return (
        candidate_advantages.astype(float).tolist(),
        float(np.mean(mask_stds)),
        degenerate_masks,
        clipped_total,
    )


def random_redundancy_tokens(
    vocab_size: int,
    length: int,
    special_token_ids: Sequence[int],
    seed: int,
) -> list[int]:
    excluded = set(special_token_ids)
    allowed = [token for token in range(vocab_size) if token not in excluded]
    if not allowed and length:
        raise ValueError("tokenizer has no non-special vocabulary tokens")
    rng = random.Random(seed)
    result = [rng.choice(allowed) for _ in range(length)]
    assert not (set(result) & excluded)
    return result


def _script_name(character: str) -> str | None:
    if character.isspace() or character.isdigit() or unicodedata.category(character)[0] in "PSNZ":
        return None
    name = unicodedata.name(character, "")
    if not name:
        return "UNKNOWN"
    if "CJK" in name or "IDEOGRAPH" in name:
        return "CJK"
    for script in (
        "LATIN",
        "CYRILLIC",
        "ARABIC",
        "HEBREW",
        "GREEK",
        "HIRAGANA",
        "KATAKANA",
        "HANGUL",
        "DEVANAGARI",
        "THAI",
    ):
        if script in name:
            return script
    return name.split()[0]


def redundancy_character_stats(text: str, token_length: int) -> dict[str, float | int]:
    characters = len(text)
    ascii_count = sum(ord(char) < 128 for char in text)
    scripts = {script for char in text if (script := _script_name(char)) is not None}
    return {
        "ascii_percentage": 100.0 * ascii_count / characters if characters else 100.0,
        "non_ascii_percentage": (
            100.0 * (characters - ascii_count) / characters if characters else 0.0
        ),
        "unique_scripts": len(scripts),
        "utf8_bytes": len(text.encode("utf-8")),
        "token_length": token_length,
    }


def longest_matching_prefix(prediction: Sequence[int], target: Sequence[int]) -> int:
    length = 0
    for predicted, expected in zip(prediction, target):
        if predicted != expected:
            break
        length += 1
    return length


def free_running_token_accuracy(prediction: Sequence[int], target: Sequence[int]) -> float:
    if not target:
        return math.nan
    matches = sum(
        predicted == expected for predicted, expected in zip(prediction, target)
    )
    return matches / len(target)


def as_jsonable(value: object) -> object:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)  # type: ignore[arg-type]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value
