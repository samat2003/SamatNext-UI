# Architecture

Both decoder-only models use 24 layers, a 32,000-token tied embedding/output matrix,
`d_model=1024`, 16 heads of width 64, RMSNorm pre-normalization, RoPE, causal PyTorch
SDPA, and bias-free dense SwiGLU FFNs.

The Hybrid alternates DeltaNet and compressed attention exactly twelve times, beginning
with DeltaNet. Compressed attention maps `X -> Q`, independently maps `X -> C` at width
512, and derives K/V from C.

DeltaNet normalizes keys and maintains `[B,H,D,D]` state in FP32. Its sequential
reference implements the delta rule token by token. Its training path solves all errors
inside each chunk with a lower-triangular solve; only chunk handoff is sequential. The
residual update is input-conditioned:

```text
r = W_out(delta_output)
g = sigmoid(W_gate(normalized_delta_input) + b_gate)
x = x + g * r
```

The public model API is shared. Labels align with input IDs and the loss applies one
causal shift. The Hybrid returns the final state of every DeltaNet layer; the Transformer
returns `None`.
