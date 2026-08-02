import json
from pathlib import Path

import pytest
import torch

from samatnext_ui.data import TASKS, UIRecord, pack_causal_sequences, read_manifest
from samatnext_ui.data.synthetic import generate_synthetic_corpus
from samatnext_ui.tokenization import (
    BASE_SPECIAL_TOKENS,
    GRAPH_CONTROL_TOKENS,
    ByteBPETokenizer,
    TokenizerConfig,
    train_byte_bpe,
    train_tokenizer_artifacts,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_tokenizer.json"


def test_committed_fixture_special_tokens_and_round_trips() -> None:
    tokenizer = ByteBPETokenizer.load(FIXTURE)
    assert tokenizer.vocab_size == 512
    samples = [
        '{"nodes":[],"edges":[]}',
        "key: value\nlist:\n  - one",
        'export const Card = () => <div className="card">Hi</div>;',
        ".card { color: #ff00aa; gap: 0.5rem; }",
        "<design><component><property>é, карточка, 🟦!?</property></component></design>",
    ]
    for sample in samples:
        assert tokenizer.decode(tokenizer.encode(sample)) == sample
    for special in BASE_SPECIAL_TOKENS:
        assert len(tokenizer.encode(special)) == 1
    control_ids = [tokenizer.token_id(token) for token in GRAPH_CONTROL_TOKENS]
    assert control_ids == list(range(control_ids[0], control_ids[0] + 64))


def test_tokenizer_determinism_hashes_and_artifacts(tmp_path) -> None:
    texts = [f"row {index}: button blue 🟦 value={index}" for index in range(200)]
    first = train_byte_bpe(texts, 400, min_frequency=1, allow_fixture=True)
    second = train_byte_bpe(texts, 400, min_frequency=1, allow_fixture=True)
    assert first.identity_hash() == second.identity_hash()
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("\n".join(texts), encoding="utf-8")
    manifest = train_tokenizer_artifacts(
        [corpus], tmp_path / "tokenizer", TokenizerConfig(400, 1), allow_fixture=True
    )
    assert len(manifest["corpora"][0]["sha256"]) == 64
    assert len(manifest["tokenizer_config_hash"]) == 64
    assert len(manifest["tokenizer_sha256"]) == 64
    assert (tmp_path / "tokenizer" / "tokenizer.json").exists()
    with pytest.raises(ValueError):
        TokenizerConfig(23_999).validate()


def test_aligned_packing_boundaries_masking_resets_and_utilization() -> None:
    packed = pack_causal_sequences(
        [[10, 11, 12], [20, 21]],
        sequence_length=5,
        bos_id=1,
        eos_id=2,
        sep_id=3,
        pad_id=0,
        mask_user_tokens=True,
        user_lengths=[1, 1],
        seed=7,
    )
    assert packed.input_ids.shape == packed.labels.shape == packed.attention_mask.shape
    assert packed.labels[~packed.attention_mask].eq(-100).all()
    assert packed.input_ids[0, -1] == packed.input_ids[1, 0]
    assert packed.reset_mask.any() and (packed.document_ids >= -1).all()
    assert 0 < packed.token_utilization <= 1
    # Labels are unshifted wherever targets are enabled.
    enabled = packed.labels.ne(-100)
    assert torch.equal(packed.labels[enabled], packed.input_ids[enabled])
    again = pack_causal_sequences(
        [[10, 11, 12], [20, 21]],
        sequence_length=5,
        bos_id=1,
        eos_id=2,
        sep_id=3,
        pad_id=0,
        mask_user_tokens=True,
        user_lengths=[1, 1],
        seed=7,
    )
    assert torch.equal(packed.input_ids, again.input_ids)


def normalized_record(task: str = "prompt_to_design_graph") -> dict:
    return {
        "id": "stable-example-id",
        "task": task,
        "input": {"prompt": "Build a card", "constraints": {}},
        "target": {"serialization": "design-graph-v1", "text": "<design>{}</design>"},
        "metadata": {
            "source": "curated",
            "license": "CC-BY-4.0",
            "quality_score": 0.98,
            "split": "train",
        },
    }


def test_all_tasks_schema_jsonl_manifest_and_synthetic_recovery(tmp_path) -> None:
    for task in TASKS:
        assert UIRecord.from_json(normalized_record(task)).task == task
    shard = tmp_path / "train.jsonl"
    shard.write_text(json.dumps(normalized_record()) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"shards": ["train.jsonl"], "tokenizer": "tok.json"}), encoding="utf-8"
    )
    records, raw = read_manifest(manifest)
    assert len(records) == 1 and raw["shards"] == ["train.jsonl"]
    corpus = generate_synthetic_corpus()
    assert len(corpus.training) == 4096 and len(corpus.validation) == 512 and corpus.seed == 31_415
    record = corpus.training[0]
    for value in record.input["constraints"].values():
        assert str(value) in record.input["prompt"]
