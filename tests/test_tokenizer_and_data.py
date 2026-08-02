import json
from pathlib import Path

import pytest
import torch

from samatnext_ui.data import UIRecord, pack_causal_sequences, read_manifest
from samatnext_ui.tokenizer import ByteBPETokenizer, train_byte_bpe

FIXTURE_TOKENIZER = Path(__file__).parent / "fixtures" / "tiny_tokenizer.json"


def test_committed_tiny_fixture_tokenizer() -> None:
    tokenizer = ByteBPETokenizer.load(FIXTURE_TOKENIZER)
    assert tokenizer.vocab_size == 320
    sample = "fixture UI 🟦"
    assert tokenizer.decode(tokenizer.encode(sample)) == sample


def test_tokenizer_determinism_and_unicode_round_trip(tmp_path) -> None:
    texts = ["button blue 🟦", "карточка amber", "button blue 🟦"]
    first = train_byte_bpe(texts, 280)
    second = train_byte_bpe(texts, 280)
    first_path, second_path = tmp_path / "first.json", tmp_path / "second.json"
    first.save(first_path)
    second.save(second_path)
    assert first_path.read_bytes() == second_path.read_bytes()
    sample = "UI: café, карточка, 🟦\n"
    assert first.decode(first.encode(sample)) == sample
    assert ByteBPETokenizer.load(first_path).encode(sample) == first.encode(sample)


def test_deterministic_causal_packing_and_partial_padding() -> None:
    first = pack_causal_sequences([[10, 11], [12]], sequence_length=4, bos_id=1, eos_id=2, pad_id=0)
    second = pack_causal_sequences(
        [[10, 11], [12]], sequence_length=4, bos_id=1, eos_id=2, pad_id=0
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(first.__dict__.values(), second.__dict__.values(), strict=True)
    )
    assert first.input_ids.shape == first.labels.shape == first.attention_mask.shape
    assert first.labels[~first.attention_mask].eq(-100).all()
    # Windows overlap by one stream token so no next-token target is skipped.
    assert first.labels[0, -1] == first.input_ids[1, 0]


def test_ui_schema_and_manifest(tmp_path) -> None:
    valid = {
        "id": "screen-1",
        "prompt": "Build a card",
        "design": {
            "nodes": [{"id": "root", "type": "screen"}, {"id": "card", "type": "card"}],
            "edges": [{"source": "root", "target": "card"}],
        },
    }
    record = UIRecord.from_json(valid)
    assert json.loads(record.canonical_text().split("<ui_graph>")[1].split("</ui_graph>")[0])
    shard = tmp_path / "train.jsonl"
    shard.write_text(json.dumps(valid) + "\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"shards": ["train.jsonl"]}), encoding="utf-8")
    records, _ = read_manifest(manifest)
    assert records == [record]
    invalid = {
        **valid,
        "design": {**valid["design"], "edges": [{"source": "missing", "target": "card"}]},
    }
    with pytest.raises(ValueError, match="endpoints"):
        UIRecord.from_json(invalid)
