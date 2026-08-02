# Data format

Production records use the normalized schema in `schemas/ui_design_graph.schema.json`.
Eight tasks are accepted: prompt-to-graph, completion, infilling, repair, graph edit,
responsive transformation, animation planning, and component selection. JSONL is
supported directly; Parquet is supported when `pyarrow` is installed.

A manifest contains an ordered `shards` list and `tokenizer` path. The production CLI
requires that manifest unless `--allow-synthetic-smoke` is explicitly provided.

Packing inserts BOS, EOS, and document separator tokens. Labels are unshifted copies of
the token stream, with user/input and padding targets optionally set to `-100`. Rows
overlap by one token so the model's single internal shift skips no targets. Position IDs,
document IDs, reset markers, unique-token count, and token utilization are retained for
future recurrent-reset integration and auditing. Seeded shuffle is deterministic.

Synthetic code lives only in `samatnext_ui.data.synthetic` and is imported lazily by
smoke paths, never by the production data package.
