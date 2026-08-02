import io
import json

import pytest
import torch

from samatnext_ui.config import smoke_hybrid_config, smoke_transformer_config
from samatnext_ui.data import pack_causal_sequences
from samatnext_ui.evaluation import greedy_generate
from samatnext_ui.modeling import HybridCausalLM, TransformerCausalLM
from samatnext_ui.training import (
    TELEMETRY_FIELDS,
    TelemetryWriter,
    Trainer,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
)


@pytest.mark.parametrize(
    ("config", "model_class"),
    (
        (smoke_hybrid_config(), HybridCausalLM),
        (smoke_transformer_config(), TransformerCausalLM),
    ),
)
def test_checkpoint_round_trip_reproduces_logits(tmp_path, config, model_class: type) -> None:
    seed_everything(7)
    model = model_class(config).eval()
    inputs = torch.randint(0, 512, (1, 6))
    expected = model(inputs).logits
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(
        path,
        model,
        step=12,
        tokenizer_identity="fixture",
        tokenizer_hash="abc",
        seeds={"global": 7},
    )
    restored = model_class(config).eval()
    assert load_checkpoint(path, restored) == 12
    actual = restored(inputs).logits
    assert expected is not None and actual is not None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert restored.lm_head.weight is restored.token_embeddings.weight
    payload = torch.load(path, weights_only=False)
    assert {
        "config_hash",
        "tokenizer_identity",
        "tokenizer_hash",
        "seeds",
        "git_commit_sha",
        "environment",
    } <= payload.keys()


@pytest.mark.parametrize(
    ("config", "model_class"),
    (
        (smoke_hybrid_config(), HybridCausalLM),
        (smoke_transformer_config(), TransformerCausalLM),
    ),
)
def test_generation_determinism_context_eos_and_mode(config, model_class: type) -> None:
    model = model_class(config).train()
    prompt = torch.tensor([[1, 4, 9]])
    first = greedy_generate(model, prompt, 4)
    second = greedy_generate(model, prompt, 4)
    assert torch.equal(first, second) and model.training
    limited = greedy_generate(model, torch.ones(1, config.max_seq_len - 1, dtype=torch.long), 10)
    assert limited.shape[1] == config.max_seq_len


@pytest.mark.parametrize(
    ("config", "model_class"),
    (
        (smoke_hybrid_config(), HybridCausalLM),
        (smoke_transformer_config(), TransformerCausalLM),
    ),
)
def test_two_step_shared_training_and_strict_telemetry(config, model_class: type) -> None:
    seed_everything(9)
    batch = pack_causal_sequences(
        [[4, 5, 6, 7], [8, 9, 10]],
        sequence_length=4,
        bos_id=1,
        eos_id=2,
        pad_id=0,
        sep_id=3,
    )
    stream = io.StringIO()
    result = Trainer(model_class(config), telemetry=TelemetryWriter(stream)).train(batch, 2)
    assert len(result.losses) == 2
    rows = [json.loads(line) for line in stream.getvalue().splitlines()]
    assert all(tuple(row.keys()) == tuple(sorted(TELEMETRY_FIELDS)) for row in rows)
    assert [row["tokens_processed"] for row in rows] == sorted(
        row["tokens_processed"] for row in rows
    )
    assert all(row["finite_gradient"] for row in rows)
    if config.model_type == "hybrid":
        assert all(row["recurrent_state_norm"] is not None for row in rows)


def test_nonfinite_loss_exits_training(monkeypatch) -> None:
    model = TransformerCausalLM(smoke_transformer_config())
    batch = pack_causal_sequences([[4, 5]], sequence_length=3, bos_id=1, eos_id=2, pad_id=0)
    original = model.forward

    def bad_forward(*args, **kwargs):
        output = original(*args, **kwargs)
        output.loss = torch.tensor(float("nan"), requires_grad=True)
        return output

    monkeypatch.setattr(model, "forward", bad_forward)
    with pytest.raises(FloatingPointError, match="non-finite loss"):
        Trainer(model).train(batch, 1)
