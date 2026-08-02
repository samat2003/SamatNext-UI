# Parameter matching

Counts are produced from real PyTorch module construction on the `meta` device by
`scripts/count_parameters.py`. Parameters are deduplicated by object identity; the LM head is an
alias of the token embedding and is counted once.

| Configuration | Unique parameters | FFN width |
|---|---:|---:|
| Hybrid official | 432,534,720 | 3,968 |
| Transformer official | 432,522,240 | 4,056 |
| Hybrid smoke | 566,888 | 64 |
| Transformer smoke | 568,608 | 72 |

The official absolute difference is 12,480 and the relative difference is
`0.0000288537`, or **0.00288537%** of the mean. The smoke absolute difference is 1,720
and the relative difference is `0.00302943`, or **0.302943%**. Both are below 0.5%.

The corrected Hybrid count includes twelve input-conditioned `1024 -> 1024` gate
projections with bias. No padding or unused matching parameters are present. Exact categorized
reports are in `reports/parameters.json` and the per-model JSON files beside it.

```bash
python scripts/count_parameters.py --output reports/parameters.json
```
