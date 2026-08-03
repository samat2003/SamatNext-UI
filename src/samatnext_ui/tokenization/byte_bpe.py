"""Deterministic local byte-level BPE training and artifact manifests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from tokenizers import (
    AddedToken,
    Tokenizer,
    decoders,
    models,
    pre_tokenizers,
    trainers,
)

BASE_SPECIAL_TOKENS = (
    "<pad>",
    "<bos>",
    "<eos>",
    "<unk>",
    "<sep>",
    "<user>",
    "<assistant>",
    "<design>",
    "</design>",
    "<component>",
    "</component>",
    "<property>",
    "</property>",
    "<edit>",
    "</edit>",
)
GRAPH_CONTROL_TOKENS = tuple(f"<graph_{index:03d}>" for index in range(64))
SPECIAL_TOKENS = BASE_SPECIAL_TOKENS + GRAPH_CONTROL_TOKENS
SCREENING_VOCAB_SIZE = 24_000
SCREENING_LEGITIMATE_ENTRIES = 23_844
SCREENING_RESERVED_TOKENS = tuple(
    f"<reserved_screening_{index:03d}>"
    for index in range(SCREENING_VOCAB_SIZE - SCREENING_LEGITIMATE_ENTRIES)
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256_bytes(encoded)


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int = SCREENING_VOCAB_SIZE
    min_frequency: int = 2
    byte_level: bool = True
    add_prefix_space: bool = False
    graph_control_tokens: int = 64

    def validate(self, *, allow_fixture: bool = False) -> None:
        minimum = len(SPECIAL_TOKENS) + 256 if allow_fixture else 24_000
        if not minimum <= self.vocab_size <= 32_000:
            raise ValueError(f"vocab_size must be between {minimum} and 32000")
        if self.min_frequency <= 0:
            raise ValueError("min_frequency must be positive")
        if self.graph_control_tokens != len(GRAPH_CONTROL_TOKENS):
            raise ValueError("graph-control reservation must remain 64 tokens")


class ByteBPETokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer

    @property
    def vocab_size(self) -> int:
        return cast(int, self._tokenizer.get_vocab_size())

    def token_id(self, token: str) -> int:
        token_id = self._tokenizer.token_to_id(token)
        if token_id is None:
            raise KeyError(token)
        return cast(int, token_id)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids = cast(list[int], self._tokenizer.encode(text, add_special_tokens=False).ids)
        return [self.token_id("<bos>"), *ids, self.token_id("<eos>")] if add_special_tokens else ids

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = False) -> str:
        return cast(str, self._tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens))

    def save(self, path: str | Path) -> None:
        self._tokenizer.save(str(path), pretty=True)

    @classmethod
    def load(cls, path: str | Path) -> ByteBPETokenizer:
        return cls(Tokenizer.from_file(str(path)))

    def identity_hash(self) -> str:
        return sha256_bytes(self._tokenizer.to_str(pretty=False).encode())


def train_byte_bpe(
    texts: Iterable[str],
    vocab_size: int = SCREENING_VOCAB_SIZE,
    *,
    min_frequency: int = 2,
    allow_fixture: bool = False,
) -> ByteBPETokenizer:
    config = TokenizerConfig(vocab_size=vocab_size, min_frequency=min_frequency)
    config.validate(allow_fixture=allow_fixture)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    special = [AddedToken(token, special=True, normalized=False) for token in SPECIAL_TOKENS]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        show_progress=False,
        special_tokens=special,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(list(texts), trainer=trainer)
    legitimate_vocab_size = tokenizer.get_vocab_size()
    if (
        vocab_size == SCREENING_VOCAB_SIZE
        and legitimate_vocab_size == SCREENING_LEGITIMATE_ENTRIES
    ):
        payload = json.loads(tokenizer.to_str(pretty=False))
        vocab = payload["model"]["vocab"]
        if len(vocab) != legitimate_vocab_size:
            raise RuntimeError("BPE model vocabulary size is internally inconsistent")
        for offset, token in enumerate(SCREENING_RESERVED_TOKENS):
            if token in vocab:
                raise RuntimeError(f"reserved token already exists in learned vocabulary: {token}")
            vocab[token] = legitimate_vocab_size + offset
        tokenizer = Tokenizer.from_str(json.dumps(payload, separators=(",", ":")))
        reserved_ids = set(range(legitimate_vocab_size, vocab_size))
        for token in SCREENING_RESERVED_TOKENS:
            encoded = tokenizer.encode(token, add_special_tokens=False).ids
            if reserved_ids.intersection(encoded):
                raise RuntimeError("reserved vocabulary entry is reachable by normal encoding")
    result = ByteBPETokenizer(tokenizer)
    if result.vocab_size != vocab_size:
        raise ValueError(
            f"corpus produced {result.vocab_size} tokens, fewer than requested {vocab_size}"
        )
    return result


def train_tokenizer_artifacts(
    corpus_paths: Sequence[str | Path],
    output_dir: str | Path,
    config: TokenizerConfig,
    *,
    allow_fixture: bool = False,
) -> dict[str, Any]:
    config.validate(allow_fixture=allow_fixture)
    paths = [Path(path) for path in corpus_paths]
    texts: list[str] = []
    corpus_hashes: list[dict[str, str]] = []
    for path in paths:
        raw = path.read_bytes()
        corpus_hashes.append({"path": str(path), "sha256": sha256_bytes(raw)})
        texts.extend(raw.decode("utf-8").splitlines())
    tokenizer = train_byte_bpe(
        texts,
        config.vocab_size,
        min_frequency=config.min_frequency,
        allow_fixture=allow_fixture,
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer_path = destination / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    ids = {token: tokenizer.token_id(token) for token in SPECIAL_TOKENS}
    control_ids = [ids[token] for token in GRAPH_CONTROL_TOKENS]
    if control_ids != list(range(control_ids[0], control_ids[0] + len(control_ids))):
        raise RuntimeError("graph-control token IDs are not contiguous")
    screening_reserved = (
        SCREENING_RESERVED_TOKENS if config.vocab_size == SCREENING_VOCAB_SIZE else ()
    )
    legitimate_size = tokenizer.vocab_size - len(screening_reserved)
    metadata: dict[str, Any] = {
        "vocab_size": tokenizer.vocab_size,
        "legitimate_corpus_vocab_size": legitimate_size,
        "reserved_token_count": len(screening_reserved),
        "reserved_token_range": (
            [legitimate_size, config.vocab_size - 1] if screening_reserved else None
        ),
        "reserved_tokens": list(screening_reserved),
        "reserved_tokens_reachable_by_normal_encoding": False,
        "special_token_ids": ids,
        "graph_control_range": [control_ids[0], control_ids[-1]],
        "no_unknown_bytes": True,
    }
    config_hash = canonical_hash(asdict(config))
    tokenizer_hash = sha256_bytes(tokenizer_path.read_bytes())
    reproducibility: dict[str, Any] = {
        "schema_version": 2,
        "release_status": "provisional_screening",
        "protocol_amendment": "exact_24k_with_156_unreachable_reserved_ids",
        "corpora": corpus_hashes,
        "training_order": [str(path) for path in paths],
        "tokenizer_config": asdict(config),
        "tokenizer_config_hash": config_hash,
        "tokenizer_sha256": tokenizer_hash,
    }
    (destination / "vocab_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (destination / "reproducibility_manifest.json").write_text(
        json.dumps(reproducibility, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return reproducibility
