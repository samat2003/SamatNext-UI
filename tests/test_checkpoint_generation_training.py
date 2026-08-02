import io
import json

import pytest
import torch

from samatnext_ui.checkpoint import load_checkpoint, save_checkpoint
from samatnext_ui.config import tiny_config
from samatnext_ui.data import pack_causal_sequences
from samatnext_ui.generation import greedy_generate
from samatnext_ui.models import HybridCausalLM, TransformerCausalLM
from samatnext_ui.training import TelemetryWriter, Trainer, seed_everything


@pytest.mark.parametrize(
    ("kind", "model_class"), (("hybrid", HybridCausalLM), ("transformer", TransformerCausalLM))
)
def test_checkpoint_round_trip_reproduces_logits(tmp_path, kind: str, model_class: type) -> None:
    seed_everything(7)
    model = model_class(tiny_config(kind)).eval()
    inputs = torch.randint(0, 257, (1, 6))
    expected = model(inputs, deltanet_mode="sequential").logits
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, step=12)
    restored = model_class(tiny_config(kind)).eval()
    assert load_checkpoint(path, restored) == 12
    actual = restored(inputs, deltanet_mode="sequential").logits
    assert expected is not None and actual is not None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert restored.lm_head.weight is restored.token_embeddings.weight


def test_greedy_generation_is_deterministic() -> None:
    seed_everything(8)
    model = HybridCausalLM(tiny_config("hybrid"))
    prompt = torch.tensor([[1, 4, 9]])
    first = greedy_generate(model, prompt, 4)
    second = greedy_generate(model, prompt, 4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


@pytest.mark.parametrize(
    ("kind", "model_class"), (("hybrid", HybridCausalLM), ("transformer", TransformerCausalLM))
)
def test_two_step_cpu_training_and_telemetry(kind: str, model_class: type) -> None:
    seed_everything(9)
    model = model_class(tiny_config(kind))
    batch = pack_causal_sequences(
        [[4, 5, 6, 7], [8, 9, 10]], sequence_length=4, bos_id=1, eos_id=2, pad_id=0
    )
    stream = io.StringIO()
    losses = Trainer(model, telemetry=TelemetryWriter(stream)).train(batch, 2)
    assert len(losses) == 2 and all(torch.isfinite(torch.tensor(losses)))
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    required = {
        "schema_version",
        "model_type",
        "step",
        "loss",
        "perplexity",
        "tokens",
        "elapsed_seconds",
        "tokens_per_second",
        "device",
        "dtype",
    }
    assert len(rows) == 2 and all(set(row) == required for row in rows)
