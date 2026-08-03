# Phase 2 provisional screening result

Both architectures completed exactly 1,000,000 supervised target tokens with
the same frozen data stream, tokenizer, packing, seed, optimizer, schedule,
context length, and microbatch. This is screening evidence only and does not
settle the scientific question.

| Endpoint metric | Hybrid | Transformer |
|---|---:|---:|
| Held-out validation loss | 6.426723 | 6.012691 |
| Canonical component F1 | 0.000000 | 0.000000 |
| Parse validity | 0.041667 | 0.000000 |
| Schema validity | 0.000000 | 0.000000 |
| Training throughput (tokens/s) | 13685.37 | 27335.97 |
| Peak reserved VRAM (GiB) | 59.84 | 47.37 |
| Full run wall time (s) | 402.60 | 82.71 |
| Estimated cost (USD) | 0.2561 | 0.0526 |

Decision: **Transformer recommended**. Hybrid's primary
capability gain was 0.000 percentage points and its held-out-loss
advantage was -6.886%. It met neither preregistered extension
threshold, so no 5M-token extension was launched.
