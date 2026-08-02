# Tokenizer

The tokenizer is trained locally with byte-level BPE. It never downloads GPT-2 or any
remote tokenizer. Production vocabulary sizes are validated between 24K and 32K; the
official size is 32K. The smaller 512-token tokenizer is explicitly fixture-only.

The required pad/BOS/EOS/unknown/separator, role, design, component, property, and edit
tokens are indivisible. IDs for `<graph_000>` through `<graph_063>` form a documented
contiguous reservation for future graph controls. The initial byte alphabet guarantees
lossless UTF-8 encoding without unknown bytes.

`scripts/train_tokenizer.py` consumes shards in manifest order and writes:

- `tokenizer.json`;
- `vocab_metadata.json`, including special IDs and the graph-control range;
- `reproducibility_manifest.json`, including ordered corpus SHA-256 hashes, canonical
  tokenizer-configuration hash, and tokenizer SHA-256.
