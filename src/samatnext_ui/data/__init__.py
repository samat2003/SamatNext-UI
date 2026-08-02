"""Production data API. Synthetic data is intentionally not imported here."""

from samatnext_ui.data.packing import PackedBatch, pack_causal_sequences
from samatnext_ui.data.schema import TASKS, UIRecord, read_manifest, read_records
from samatnext_ui.tokenization import ByteBPETokenizer


def tokenize_records(records: list[UIRecord], tokenizer: ByteBPETokenizer) -> list[list[int]]:
    return [tokenizer.encode(record.canonical_text()) for record in records]


__all__ = [
    "TASKS",
    "PackedBatch",
    "UIRecord",
    "pack_causal_sequences",
    "read_manifest",
    "read_records",
    "tokenize_records",
]
