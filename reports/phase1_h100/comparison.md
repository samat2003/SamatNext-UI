# Phase 1 benchmark comparison

Status: `executed`. Frozen Git SHA: `27fd8db4b329f07bec8a5f67b43c4c043132c744`.

| Sequence | Common microbatch | Model | tokens/s | median step (s) | forward (s) | backward (s) | optimizer (s) | peak allocated GiB | peak reserved GiB |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | 58 | hybrid | 21385.41 | 1.0404 | 0.2819 | 0.7054 | 0.0219 | 69.85 | 70.64 |
| 512 | 58 | transformer | 28784.44 | 0.7730 | 0.2022 | 0.5228 | 0.0218 | 53.19 | 54.01 |
| 1024 | 28 | hybrid | 19607.60 | 1.0944 | 0.2886 | 0.7561 | 0.0217 | 68.01 | 68.59 |
| 1024 | 28 | transformer | 25984.47 | 0.8258 | 0.2174 | 0.5674 | 0.0211 | 52.18 | 53.18 |
| 2048 | 14 | hybrid | 16497.95 | 1.2984 | 0.3304 | 0.9157 | 0.0220 | 68.85 | 69.40 |
| 2048 | 14 | transformer | 21469.49 | 0.9977 | 0.2698 | 0.6757 | 0.0220 | 53.49 | 54.49 |

Capacity-search OOMs are expected and are not benchmark failures. Measurements are hardware-system results only; they do not answer the scientific model-comparison question.
