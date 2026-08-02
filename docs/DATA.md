# Production data contract

Production input is UTF-8 JSONL following `schemas/ui_design_graph.schema.json`. Node
IDs must be unique and every edge endpoint must reference a node. A manifest is a JSON
object containing ordered relative shard paths and a tokenizer path, for example:

```json
{"shards": ["train-000.jsonl", "train-001.jsonl"], "tokenizer": "tokenizer.json"}
```

Shard and line order define tokenizer training and packing order. Records are rendered
as canonical JSON with sorted keys, wrapped in explicit prompt/graph tags, then packed
into a causal token stream with BOS/EOS document boundaries. Final partial rows are
padded, masked, and assigned `-100` labels.

The production CLI refuses to run without a manifest. Synthetic UI grammar is reachable
only through the explicit `--allow-synthetic-smoke` flag and is not production data.
