"""Deterministic aligned-label causal packing."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedBatch:
    input_ids: Tensor
    labels: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    document_ids: Tensor
    reset_mask: Tensor
    token_utilization: float
    unique_tokens: int


def pack_causal_sequences(
    sequences: list[list[int]],
    *,
    sequence_length: int,
    bos_id: int,
    eos_id: int,
    pad_id: int,
    sep_id: int | None = None,
    mask_user_tokens: bool = False,
    user_lengths: list[int] | None = None,
    seed: int = 0,
    shuffle: bool = False,
) -> PackedBatch:
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least two")
    if user_lengths is not None and len(user_lengths) != len(sequences):
        raise ValueError("user_lengths must match sequences")
    order = list(range(len(sequences)))
    if shuffle:
        random.Random(seed).shuffle(order)
    separator = eos_id if sep_id is None else sep_id
    stream: list[int] = []
    docs: list[int] = []
    resets: list[bool] = []
    trainable: list[bool] = []
    stream_positions: list[int] = []
    for order_index, sequence_index in enumerate(order):
        sequence = sequences[sequence_index]
        user_length = 0 if user_lengths is None else user_lengths[sequence_index]
        tokens = [bos_id, *sequence, eos_id]
        for offset, token in enumerate(tokens):
            stream.append(token)
            docs.append(sequence_index)
            resets.append(offset == 0)
            trainable.append(not mask_user_tokens or offset > user_length)
            stream_positions.append(offset)
        if order_index + 1 < len(order):
            stream.append(separator)
            docs.append(sequence_index)
            resets.append(False)
            trainable.append(True)
            stream_positions.append(len(tokens))
    if len(stream) < 2:
        raise ValueError("at least one predictable token is required")

    rows: list[list[int]] = []
    labels: list[list[int]] = []
    masks: list[list[bool]] = []
    positions: list[list[int]] = []
    document_rows: list[list[int]] = []
    reset_rows: list[list[bool]] = []
    stride = sequence_length - 1
    for start in range(0, len(stream) - 1, stride):
        stop = min(start + sequence_length, len(stream))
        valid = stop - start
        padding = sequence_length - valid
        row = stream[start:stop]
        row_labels = [token if trainable[index] else -100 for index, token in enumerate(row, start)]
        rows.append(row + [pad_id] * padding)
        labels.append(row_labels + [-100] * padding)
        masks.append([True] * valid + [False] * padding)
        document_rows.append(docs[start:stop] + [-1] * padding)
        reset_rows.append(resets[start:stop] + [False] * padding)
        positions.append(stream_positions[start:stop] + [0] * padding)
    input_tensor = torch.tensor(rows, dtype=torch.long)
    mask_tensor = torch.tensor(masks, dtype=torch.bool)
    utilization = float(mask_tensor.sum()) / mask_tensor.numel()
    return PackedBatch(
        input_tensor,
        torch.tensor(labels, dtype=torch.long),
        mask_tensor,
        torch.tensor(positions, dtype=torch.long),
        torch.tensor(document_rows, dtype=torch.long),
        torch.tensor(reset_rows, dtype=torch.bool),
        utilization,
        len(stream),
    )
