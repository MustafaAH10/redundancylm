from redundancy_utils import (
    DECODER_NO_REDUNDANCY_PREFIX,
    DECODER_WITH_REDUNDANCY_PREFIX,
    DELETION_AWARE_PREFIX,
    DELETION_AWARE_SUFFIX,
    REDUNDANCY_PREFIX,
    tokenizer_fingerprint,
)


def test_prompts_use_plain_redundancy_terminology() -> None:
    prompts = (
        REDUNDANCY_PREFIX,
        DECODER_WITH_REDUNDANCY_PREFIX,
        DECODER_NO_REDUNDANCY_PREFIX,
        DELETION_AWARE_PREFIX,
        DELETION_AWARE_SUFFIX,
    )
    forbidden_terms = ("side" + "car", "pa" + "rity")
    assert all(
        term not in prompt.lower()
        for prompt in prompts
        for term in forbidden_terms
    )
    assert "redundancy tokens" in REDUNDANCY_PREFIX.lower()
    assert DELETION_AWARE_SUFFIX.strip() == "REDUNDANCY:"


class _FakeTokenizer:
    def __init__(self, vocab: dict[str, int]) -> None:
        self._vocab = vocab
        self.all_special_ids = [99]

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [self._vocab.get(character, 0) for character in text]


def test_tokenizer_fingerprint_detects_vocabulary_changes() -> None:
    first = _FakeTokenizer({"a": 1, "b": 2})
    same = _FakeTokenizer({"b": 2, "a": 1})
    changed = _FakeTokenizer({"a": 2, "b": 1})

    assert tokenizer_fingerprint(first) == tokenizer_fingerprint(same)
    assert tokenizer_fingerprint(first) != tokenizer_fingerprint(changed)
