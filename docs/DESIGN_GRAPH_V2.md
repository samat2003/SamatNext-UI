# Design graph v2

`design-graph-v2` is the frozen production target representation for real UI-library evidence. `design-graph-v1` remains available only for the repository's controlled synthetic smoke set; existing v1 records are never reinterpreted as v2.

Every v2 target is canonical JSON wrapped in `<design>` and `</design>`. It records the React framework, original library, page type and purpose, explicit design tokens, a library-neutral component tree, semantic interactions, and responsive changes. Each node preserves the canonical `component`, canonical taxonomy `kind`, original `library_component`, and original `library`.

The JSON Schema is frozen at `schemas/design_graph_v2.schema.json`. The reviewable taxonomy and library mappings are frozen in `configs/component_taxonomy.yaml` and `configs/library_component_mappings/`.

## Semantic invariants

- There is exactly one `Page` node with kind `page`.
- Node identifiers are unique. Canonicalization renumbers them `n0`, `n1`, ... in ordered containment depth-first order.
- Every non-root node has exactly one containment parent.
- Containment is connected, acyclic, and free of duplicate edges.
- Each parent's sibling orders are unique and contiguous from zero.
- All edge, interaction, and responsive endpoints exist.
- Props contain stable JSON data only. Callbacks, event handlers, imports, source expressions, CSS/class dumps, framework IDs, test IDs, and executable payloads are rejected.
- Object properties are serialized with stable lexical ordering. Meaningful sibling order is preserved.
- The fully formatted prompt and target must fit the official 2,048-token context. No artificial component-count limit is imposed.

## Minimal canonical example

```json
{"edges":[{"order":0,"source":"n0","target":"n1","type":"contains"}],"framework":"react","interactions":[{"event":"click","source":"n1","target":"n1","type":"toggles"}],"library":"shadcn-ui","nodes":[{"component":"Page","id":"n0","kind":"page","library":"shadcn-ui","library_component":null,"props":{}},{"component":"Sidebar","id":"n1","kind":"sidebar","library":"shadcn-ui","library_component":"Sidebar","props":{"collapsible":true}}],"page":{"purpose":"analytics","type":"dashboard"},"responsive":[{"breakpoint":"mobile","change":"collapse","target":"n1"}],"schema_version":"design-graph-v2","tokens":{"accent":"blue","density":"compact","radius":"medium","theme":"dark","typography":"sans"}}
```

Production records must use `task = prompt_to_design_graph` and `target.serialization = design-graph-v2`. A v2 label attached to a v1-shaped payload fails schema validation.
