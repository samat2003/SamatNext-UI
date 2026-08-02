# Parameter matching

The reports count unique `torch.nn.Parameter` objects, so the shared embedding/LM-head
weight is counted once. Both constructors also assert by test that
`model.lm_head.weight is model.token_embeddings.weight`.

For `d=1024`, every bias-free dense SwiGLU contributes `3*d*f` parameters per layer.
All models have 24 layers, a 32,000 by 1,024 shared embedding, two RMSNorm vectors per
layer, and a final RMSNorm.

The Hybrid uses `f=4096`. Each of its 12 DeltaNet blocks has Q/K/V/output matrices, a
16-output beta projection (including its 16-element bias), and a 1,024-element learned
residual gate. Each of its 12 compressed-attention blocks has Q (`d*d`), compression
(`d*512`), KV (`512*2d`), and output (`d*d`) matrices. This totals **429,388,992**.

The Transformer uses `f=4016`, the closest multiple of eight to the exact matching
width, and four `d*d` attention matrices in every layer. This totals **429,573,120**.

The absolute difference is **184,128** parameters. Dividing by the mean count gives
**0.0004287221**, or **0.04287221%**, below both the required 0.5% and preferred 0.25%.
Both totals lie within 428M–437M. Reproduce the exact machine-readable report with:

```bash
python scripts/count_parameters.py --output reports/parameters.json
```
