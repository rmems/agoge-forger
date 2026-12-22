import json
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from typer.testing import CliRunner

from agoge_forger.cli import app
from agoge_forger.models import lora_targets


@pytest.mark.parametrize("entry_point", ["function", "cli"])
def test_lora_discovery_matches_pinned_minicpm5_inventory(monkeypatch, tmp_path, entry_point):
    # Saved inventory at repository commit 67c6df59e6946c7408ec9e20ca9fec6e14248c9c,
    # for MiniCPM5 revision 156170697656c48f69915b33a2fb44110242187c.
    inventory = (
        Path(__file__).resolve().parents[1]
        / "reports/model-compatibility/2026-09-11/minicpm5/lora-targets.json"
    )
    expected = json.loads(inventory.read_text(encoding="utf-8"))
    # Preserve the 24-layer Llama module layout with tiny, randomly initialized
    # CPU tensors. No pretrained config, tokenizer, or weights are downloaded.
    model = LlamaForCausalLM(
        LlamaConfig(
            architectures=["LlamaForCausalLM"],
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=24,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )
    calls = []

    def load_base_model(model_id, trust_remote_code, quant_config):
        calls.append((model_id, trust_remote_code, quant_config))
        return model, None

    def unexpected_parameters(*args, **kwargs):
        pytest.fail("LoRA discovery must not traverse module parameters")

    monkeypatch.setattr(lora_targets, "load_base_model", load_base_model)
    monkeypatch.setattr(torch.nn.Module, "parameters", unexpected_parameters)
    out_path = tmp_path / "reports" / "lora-targets.json"
    if entry_point == "function":
        report = lora_targets.inspect_lora_targets(expected["model_id"], out_path=str(out_path))
        assert report == expected
    else:
        result = CliRunner().invoke(
            app,
            [
                "inspect-lora-targets",
                "--model-id",
                expected["model_id"],
                "--out",
                str(out_path),
            ],
        )
        assert result.exit_code == 0, result.output

    assert calls == [(expected["model_id"], False, None)]
    assert json.loads(out_path.read_text(encoding="utf-8")) == expected
