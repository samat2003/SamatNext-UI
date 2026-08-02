"""Deterministic, fully local byte-level BPE tokenizer utilities."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, cast

from tokenizers import (  # type: ignore[import-untyped]
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")


class ByteBPETokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return cast(int, self._tokenizer.get_vocab_size())

    def token_id(self, token: str) -> int:
        value = self._tokenizer.token_to_id(token)
        if value is None:
            raise KeyError(token)
        return cast(int, value)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = cast(list[int], self._tokenizer.encode(text, add_special_tokens=False).ids)
        if add_special_tokens:
            return [self.token_id("<bos>"), *ids, self.token_id("<eos>")]
        return ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        return cast(str, self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def save(self, path: str | Path) -> None:
        self._tokenizer.save(str(path), pretty=True)

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        return cls(Tokenizer.from_file(str(path)))


def train_byte_bpe(
    texts: Iterable[str], vocab_size: int, *, min_frequency: int = 1
) -> ByteBPETokenizer:
    """Train deterministically from an explicitly ordered local text stream."""
    if vocab_size < 260:
        raise ValueError("byte BPE vocab_size must be at least 260")
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=False,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(list(texts), trainer=trainer)
    return ByteBPETokenizer(tokenizer)


def load_tokenizer_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("tokenizer config must be a JSON object")
    return value
