# UI Library Graph v2 dataset

This directory preserves the licensed, deduplicated dataset build produced by
the bounded H100 run. It is an **audit snapshot, not a training release**.

The shard contents and split assignments are complete, but the files in
`manifests/` are provisional. They record token counts from the tokenizer
candidate used during split selection. The required frozen 32,000-entry
tokenizer was not produced: the final canonical train-only corpus supported
only 23,844 entries. Consequently, the referenced tokenizer artifact is
intentionally absent and these manifests must not be used to launch training.

See `reports/phase2_launch_status.json` and
`../../docs/PHASE2_LAUNCH_REPORT.md` for the gate result. Releasing this
dataset requires adding legitimate licensed direct-source material or an
explicit protocol change, followed by rebuilding the tokenizer, regenerating
all manifests to a fixed point, and running release validation.

The source lock pins eight MIT-licensed upstream repositories to exact commits
and license hashes. Corresponding license texts are retained in `LICENSES/`.
