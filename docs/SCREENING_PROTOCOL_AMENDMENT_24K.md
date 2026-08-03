# Provisional screening protocol amendment: exact 24K vocabulary

Status: `provisional_screening`  
Effective date: 2026-08-03

The bounded direct-source train-only corpus supports 23,844 legitimate BPE
vocabulary entries under the frozen byte-level BPE procedure. The earlier 32K
requirement cannot be reached without adding irrelevant material or violating
the corpus-integrity boundary. For the accelerated screening experiment, the
official vocabulary size is therefore amended to exactly 24,000.

The tokenizer retains every required special token and all 64 graph-control
tokens. IDs 0 through 23,843 are the legitimate corpus-trained vocabulary.
IDs 23,844 through 23,999 are named `<reserved_screening_000>` through
`<reserved_screening_155>`. They are inserted directly into the BPE model
vocabulary without merge rules or added-token matching, so normal encoding
cannot emit them. The build validates this property for every reserved token.

No duplicate examples, metadata, held-out records, synthetic text, unrelated
corpora, or new sources are used. The tokenizer is trained only from the final
train split's canonical corpus. The release and all reports are labeled
`provisional_screening`; the full 200-record audit remains mandatory before a
later formal experiment.

Only `vocab_size` changes in the official Hybrid and Transformer model
configurations. Layer counts, dimensions, FFN widths, mixers, recurrence,
attention, initialization, optimizer defaults, and all other architecture
fields remain unchanged. Because input embeddings and the LM head are tied,
the constructed module parameter counts are authoritative.
