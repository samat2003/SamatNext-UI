"""Sequential and chunk-parallel DeltaNet with an input-conditioned residual gate."""

from __future__ import annotations

import math
from typing import cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from samatnext_ui.modeling.layers import RotaryEmbedding


class DeltaNet(nn.Module):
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
        self.d_model, self.num_heads, self.head_dim = d_model, num_heads, head_dim
        self.chunk_size, self.rope = chunk_size, rope
        self.q_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.k_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.v_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.beta_proj = nn.Linear(d_model, num_heads, bias=True, device=device)
        self.out_proj = nn.Linear(d_model, d_model, bias=False, device=device)
        self.gate_proj = nn.Linear(d_model, d_model, bias=True, device=device)

    def gate(self, normalized_input: Tensor) -> Tensor:
        return torch.sigmoid(self.gate_proj(normalized_input))

    def _project(
        self, x: Tensor, position_ids: Tensor | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        def heads(value: Tensor) -> Tensor:
            return value.view(
                value.shape[0], value.shape[1], self.num_heads, self.head_dim
            ).transpose(1, 2)

        q, k = self.rope(heads(self.q_proj(x)), heads(self.k_proj(x)), position_ids)
        return (
            q.float(),
            F.normalize(k.float(), p=2.0, dim=-1),
            heads(self.v_proj(x)).float(),
            torch.sigmoid(self.beta_proj(x).float()).transpose(1, 2),
        )

    @staticmethod
    def _mask(x: Tensor, attention_mask: Tensor | None) -> Tensor:
        if attention_mask is None:
            return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        if attention_mask.shape != x.shape[:2]:
            raise ValueError("attention_mask must have shape [batch, sequence]")
        return attention_mask.bool()

    def _initial(self, x: Tensor, initial_state: Tensor | None) -> Tensor:
        expected = (x.shape[0], self.num_heads, self.head_dim, self.head_dim)
        if initial_state is not None:
            if initial_state.shape != expected:
                raise ValueError(f"initial_state must have shape {expected}")
            return initial_state.float()
        return torch.zeros(expected, dtype=torch.float32, device=x.device)

    def _finish(self, recurrent: Tensor, normalized_input: Tensor) -> Tensor:
        projected = self.out_proj(recurrent.to(normalized_input.dtype))
        return cast(Tensor, projected * self.gate(normalized_input).to(projected.dtype))

    def sequential(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, k, v, beta = self._project(x, position_ids)
        valid, state = self._mask(x, attention_mask), self._initial(x, initial_state)
        outputs: list[Tensor] = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for position in range(x.shape[1]):
            key, value = k[:, :, position], v[:, :, position]
            active = valid[:, position, None, None]
            prediction = torch.einsum("bhd,bhde->bhe", key, state)
            error = beta[:, :, position].unsqueeze(-1) * (value - prediction)
            update = torch.einsum("bhd,bhe->bhde", key, error)
            state = state + torch.where(active.unsqueeze(-1), update, torch.zeros_like(update))
            output = torch.einsum("bhd,bhde->bhe", q[:, :, position], state) * scale
            outputs.append(torch.where(active, output, torch.zeros_like(output)))
        recurrent = (
            torch.stack(outputs, dim=2).transpose(1, 2).reshape_as(x)
            if outputs
            else x.new_zeros(x.shape)
        )
        return self._finish(recurrent, x), state

    def chunk_parallel(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        q, k, v, beta = self._project(x, position_ids)
        valid, state = self._mask(x, attention_mask), self._initial(x, initial_state)
        outputs: list[Tensor] = []
        scale = 1.0 / math.sqrt(self.head_dim)
        for start in range(0, x.shape[1], self.chunk_size):
            stop = min(start + self.chunk_size, x.shape[1])
            qc, kc, vc = q[:, :, start:stop], k[:, :, start:stop], v[:, :, start:stop]
            bc = beta[:, :, start:stop]
            mask = valid[:, None, start:stop]
            kc, bc = kc * mask.unsqueeze(-1), bc * mask
            inherited = torch.einsum("bhcd,bhde->bhce", kc, state)
            rhs = bc.unsqueeze(-1) * (vc - inherited)
            feedback = torch.tril(torch.einsum("bhcd,bhsd->bhcs", kc, kc), diagonal=-1)
            identity = torch.eye(stop - start, dtype=torch.float32, device=x.device)
            errors = torch.linalg.solve_triangular(
                identity + bc.unsqueeze(-1) * feedback, rhs, upper=False
            )
            inherited_output = torch.einsum("bhcd,bhde->bhce", qc * scale, state)
            causal = torch.tril(torch.einsum("bhcd,bhsd->bhcs", qc * scale, kc))
            outputs.append(
                (inherited_output + torch.einsum("bhcs,bhse->bhce", causal, errors))
                * mask.unsqueeze(-1)
            )
            state = state + torch.einsum("bhcd,bhce->bhde", kc, errors)
        recurrent = (
            torch.cat(outputs, dim=2).transpose(1, 2).reshape_as(x)
            if outputs
            else x.new_zeros(x.shape)
        )
        return self._finish(recurrent, x), state

    def forward(
        self,
        x: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if self.training:
            return self.chunk_parallel(x, attention_mask, position_ids)
        return self.sequential(x, attention_mask, position_ids)
