from pathlib import Path

import pytest

from agoge_forger.config import ExperimentConfig, load_config


def test_flat_yaml_uses_typed_defaults(tmp_path):
    dataset = tmp_path / "sample.jsonl"
    dataset.write_text('{"text": "example"}\n', encoding="utf-8")
    config_path = tmp_path / "minimal.yaml"
    config_path.write_text("model_id: test-model\ndataset_path: sample.jsonl\n", encoding="utf-8")

    assert load_config(str(config_path)) == ExperimentConfig(
        model_id="test-model", dataset_path=str(dataset.resolve())
    )


def test_flat_yaml_preserves_explicit_null_and_shard_size(tmp_path):
    (tmp_path / "sample.jsonl").write_text('{"text": "example"}\n', encoding="utf-8")
    config_path = tmp_path / "overrides.yaml"
    config_path.write_text(
        "model_id: test-model\ndataset_path: sample.jsonl\n"
        "save_total_limit: null\nmax_shard_size: 2GB\n",
        encoding="utf-8",
    )

    config = load_config(str(config_path))

    assert config.training.save_total_limit is None
    assert config.runtime.max_shard_size == "2GB"


def test_load_minicpm5_code_repair_template(tmp_path):
    root = Path(__file__).resolve().parents[1]
    template = (root / "configs/minicpm5_code_repair.yaml.example").read_text(encoding="utf-8")
    (tmp_path / "sample.jsonl").write_text('{"text": "example"}\n', encoding="utf-8")
    config_path = tmp_path / "code_repair.yaml"
    config_path.write_text(
        template.replace("../datasets/code_repair/splits/train.jsonl", "sample.jsonl"),
        encoding="utf-8",
    )

    config = load_config(str(config_path))

    assert config.revision == "156170697656c48f69915b33a2fb44110242187c"
    assert config.training.completion_only_loss is True
    assert config.training.learning_rate == pytest.approx(0.0001)
    assert config.quantization.load_in_4bit is True
    assert config.lora.target_modules == []
    assert config.lora.target_modules_mode == "discover_required"
