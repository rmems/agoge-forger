from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from agoge_forger.cli import app
from agoge_forger.config import load_config
from agoge_forger.train.qlora import train_qlora


def test_train_qlora_honors_canary_yaml_load_in_4bit_true():
    config = load_config("configs/minicpm5_canary.yaml")
    assert config.quantization.load_in_4bit is True
    provenance = MagicMock()

    with (
        patch(
            "agoge_forger.train.qlora.producer_provenance_from_config",
            return_value=provenance,
        ),
        patch("agoge_forger.train.qlora.run_training") as mock_run,
    ):
        train_qlora(config)

    mock_run.assert_called_once_with(config, producer_provenance=provenance)
    passed = mock_run.call_args.args[0]
    assert passed.quantization.load_in_4bit is True
    assert config.quantization.load_in_4bit is True


def _write_cli_config(tmp_path: Path, quantization_yaml: str) -> Path:
    (tmp_path / "data.jsonl").write_text('{"text": "fixture"}\n', encoding="utf-8")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"model_id: unused-model\ndataset_path: data.jsonl\n{quantization_yaml}",
        encoding="utf-8",
    )
    return config_path


@pytest.fixture
def qlora_trainer():
    with (
        patch("agoge_forger.train.qlora.producer_provenance_from_config"),
        patch("agoge_forger.train.qlora.run_training") as trainer,
    ):
        yield trainer


@pytest.mark.parametrize(
    ("quantization_yaml", "expected"),
    [("load_in_4bit: false\n", False), ("load_in_4bit: true\n", True), ("", True)],
    ids=["flat-false", "flat-true", "omitted"],
)
def test_train_qlora_cli_preserves_flat_quantization(
    tmp_path, qlora_trainer, quantization_yaml, expected
):
    config = _write_cli_config(tmp_path, quantization_yaml)
    result = CliRunner().invoke(app, ["train-qlora", "--config", str(config)])

    assert result.exit_code == 0, result.exception
    qlora_trainer.assert_called_once()
    assert qlora_trainer.call_args.args[0].quantization.load_in_4bit is expected


@pytest.mark.parametrize(
    "quantization_yaml",
    [
        "quantization:\n  load_in_4bit: false\n",
        "load_in_4bit: false\nquantization:\n  load_in_4bit: true\n",
        "quantization:\n  bnb_4bit_compute_dtype: float16\n",
    ],
    ids=["nested-only", "conflicting", "nested-compute-dtype"],
)
def test_train_qlora_cli_rejects_nested_quantization(
    tmp_path, caplog, qlora_trainer, quantization_yaml
):
    config = _write_cli_config(tmp_path, quantization_yaml)
    result = CliRunner().invoke(app, ["train-qlora", "--config", str(config)])

    qlora_trainer.assert_not_called()
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "'quantization' section" in caplog.text
    assert "top-level YAML keys" in caplog.text
    for key in (
        "load_in_4bit",
        "bnb_4bit_quant_type",
        "bnb_4bit_compute_dtype",
        "bnb_4bit_use_double_quant",
    ):
        assert key in caplog.text
