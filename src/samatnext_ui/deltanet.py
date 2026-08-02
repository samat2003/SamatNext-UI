"""Reference and chunk-parallel DeltaNet recurrence."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from samatnext_ui.layers import RotaryEmbedding


class DeltaNet(nn.Module):
    """Multi-head delta-rule recurrence with an FP32 state.

    Chunk handoffs are sequential; all tokens within a chunk are solved together.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        head_dim: int,
        chunk_size: int,
        rope: RotaryEmbedding,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.chunk_size = chunk_size
        self.rope = rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.beta_proj = nn.Linear(d_model, num_heads, bias=True, device=device)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.residual_gate = nn.Parameter(torch.zeros(d_model, device=device))

    def _project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        def heads(value: Tensor) -> Tensor:
            return value.view(
                value.shape[0], value.shape[1], self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k = self.rope(heads(self.q_proj(x)), heads(self.k_proj(x)))
        k = F.normalize(k.float(), p=2.0, dim=-1)
        v = heads(self.v_proj(x)).float()
        beta = torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2)
        return q.float(), k, v, beta

    @staticmethod
    def _validate_mask(x: Tensor, attention_mask: Tensor | None) -> Tensor:
        if attention_mask is None:
            return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if attention_mask.shape != x.shape[:2]:
            raise ValueError("attention_mask must have shape [batch, sequence]")
        return attention_mask.bool()

    def sequential(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, k, v, beta = self._project(x)
        valid = self._validate_mask(x, attention_mask)
        state = (
            torch.zeros(
                x.shape[0],
                self.num_heads,
                self.head_dim,
                self.head_dim,
                dtype=torch.float32,
                device=x.device,
            )
            if initial_state is None
            else initial_state.float()
        )
        outputs: list[Tensor] = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for position in range(x.shape[1]):
            key = k[:, :, position]
            value = v[:, :, position]
            rate = beta[:, :, position].unsqueeze(-1)
            active = valid[:, position, None, None]
            prediction = torch.einsum("bhd,bhde->bhe", key, state)
            error = rate * (value - prediction)
            update = torch.einsum("bhd,bhe->bhde", key, error)
            state = state + torch.where(active.unsqueeze(-1), update, torch.zeros_like(update))
            output = torch.einsum("bhd,bhde->bhe", q[:, :, position], state) * scale
            outputs.append(torch.where(active, output, torch.zeros_like(output)))
        if outputs:
            recurrent = torch.stack(outputs, dim=2).transpose(1, 2).reshape_as(x)
        else:
            recurrent = x.new_zeros(x.shape)
        projected = self.out_proj(recurrent.to(x.dtype))
        gated = projected * torch.sigmoid(self.residual_gate).to(projected.dtype)
        return gated, state

    def chunk_parallel(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, k, v, beta = self._project(x)
        valid = self._validate_mask(x, attention_mask)
        state = (
            torch.zeros(
                x.shape[0],
                self.num_heads,
                self.head_dim,
                self.head_dim,
                dtype=torch.float32,
                device=x.device,
            )
            if initial_state is None
            else initial_state.float()
        )
        outputs: list[Tensor] = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for start in range(0, x.shape[1], self.chunk_size):
            stop = min(start + self.chunk_size, x.shape[1])
            qc, kc, vc, bc = (
                q[:, :, start:stop],
                k[:, :, start:stop],
                v[:, :, start:stop],
                beta[:, :, start:stop],
            )
            mask = valid[:, None, start:stop]
            kc = kc * mask.unsqueeze(-1)
            bc = bc * mask
            inherited = torch.einsum("bhcd,bhde->bhce", kc, state)
            rhs = bc.unsqueeze(-1) * (vc - inherited)
            covariance = torch.einsum("bhcd,bhsd->bhcs", kc, kc)
            feedback = torch.tril(covariance, diagonal=-1)
            size = stop - start
            identity = torch.eye(size, dtype=torch.float32, device=x.device)
            system = identity + bc.unsqueeze(-1) * feedback
            errors = torch.linalg.solve_triangular(system, rhs, upper=False)
            memory_out = torch.einsum("bhcd,bhde->bhce", qc * scale, state)
            causal_weights = torch.tril(torch.einsum("bhcd,bhsd->bhcs", qc * scale, kc))
            intra_out = torch.einsum("bhcs,bhse->bhce", causal_weights, errors)
            outputs.append((memory_out + intra_out) * mask.unsqueeze(-1))
            state = state + torch.einsum("bhcd,bhce->bhde", kc, errors)
        if outputs:
            recurrent = torch.cat(outputs, dim=2).transpose(1, 2).reshape_as(x)
        else:
            recurrent = x.new_zeros(x.shape)
        projected = self.out_proj(recurrent.to(x.dtype))
        gated = projected * torch.sigmoid(self.residual_gate).to(projected.dtype)
        return gated, state

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        *,
        mode: str = "chunk",
    ) -> Tensor:
        if mode == "chunk":
            return self.chunk_parallel(x, attention_mask)[0]
        if mode == "sequential":
            return self.sequential(x, attention_mask)[0]
        raise ValueError("DeltaNet mode must be 'chunk' or 'sequential'")
