import asyncio
from types import SimpleNamespace

import pytest

from run_train import _sample_redundancy_candidate


class _ModelInput:
    @staticmethod
    def from_ints(tokens):
        return list(tokens)


class _SamplingParams:
    def __init__(self, **values):
        self.__dict__.update(values)


class _Sampler:
    def __init__(self, sequences):
        self.sequences = iter(sequences)
        self.seeds = []

    async def sample_async(self, *, prompt, num_samples, sampling_params):
        assert prompt == [1, 2]
        assert num_samples == 1
        self.seeds.append(sampling_params.seed)
        return SimpleNamespace(sequences=[next(self.sequences)])


class _Tokenizer:
    @staticmethod
    def decode(tokens):
        return f"decoded:{tokens}"


def _sequence(tokens):
    return SimpleNamespace(
        tokens=tokens,
        logprobs=[-0.1 for _ in tokens],
    )


def test_eos_only_redundancy_rollout_is_retried_with_a_new_seed() -> None:
    sampler = _Sampler([_sequence([99]), _sequence([10, 99])])
    candidate = asyncio.run(
        _sample_redundancy_candidate(
            sampler,
            SimpleNamespace(ModelInput=_ModelInput, SamplingParams=_SamplingParams),
            _Tokenizer(),
            [1, 2],
            max_tokens=24,
            temperature=1.0,
            top_p=0.8,
            top_k=20,
            seed=42,
            special_token_ids=[99],
            terminal_token_ids=[99],
            max_retries=3,
        )
    )

    assert candidate.tokens == [10]
    assert candidate.logprobs == [-0.1]
    assert candidate.sampling_retries == 1
    assert sampler.seeds == [42, 100_000_045]


def test_eos_only_redundancy_rollout_fails_after_bounded_retries() -> None:
    sampler = _Sampler([_sequence([99]), _sequence([99])])
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        asyncio.run(
            _sample_redundancy_candidate(
                sampler,
                SimpleNamespace(
                    ModelInput=_ModelInput,
                    SamplingParams=_SamplingParams,
                ),
                _Tokenizer(),
                [1, 2],
                max_tokens=24,
                temperature=1.0,
                top_p=0.8,
                top_k=20,
                seed=42,
                special_token_ids=[99],
                terminal_token_ids=[99],
                max_retries=1,
            )
        )
