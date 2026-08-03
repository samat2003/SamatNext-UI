# UI Library Graph v2 dataset

This directory contains the licensed, deduplicated dataset frozen for the
accelerated experiment. Its release status is **`provisional_screening`**; it
is not the later formal-experiment release.

The formally amended tokenizer contains exactly 24,000 entries: 23,844
legitimate corpus-trained entries plus 156 clearly named reserved IDs that
normal encoding cannot emit. All special and graph-control tokens are
preserved. No new sources, held-out records, metadata, duplicates, synthetic
text, or unrelated material were used to train it.

The manifests, tokenizer, split hashes, and exact 1M-token cycling policy are
frozen. Automated validation passed 9,306 checks. The deterministic 50-record
audit passed with coverage of every source library and major page category;
the formal 200-record audit remains pending.

The source lock pins eight MIT-licensed upstream repositories to exact commits
and license hashes. Corresponding license texts are retained in `LICENSES/`.
See `../../docs/SCREENING_PROTOCOL_AMENDMENT_24K.md` and
`../../reports/phase2_screening/REPORT.md` for the protocol and results.
