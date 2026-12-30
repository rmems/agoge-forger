from pathlib import Path

from agoge_forger.config import ExperimentConfig, load_config


def test_load_minicpm5_canary_config():
    config = load_config("configs/minicpm5_canary.yaml")
    assert isinstance(config, ExperimentConfig)
    assert config.model_id == "openbmb/MiniCPM5-1B-Base"
    assert config.revision is None
    assert config.training.batch_size == 1
    assert config.quantization.load_in_4bit is True


def test_load_granite_flagship_template():
    config = load_config("configs/granite_4_1_flagship.yaml")
    assert isinstance(config, ExperimentConfig)
    assert config.model_id == "ibm-granite/granite-4.1-3b-base"
    assert config.trust_remote_code is False


def test_revision_is_optional_and_defaults_to_none(tmp_path):
    (tmp_path / "data.jsonl").write_text("{}\n")
    config_path = tmp_path / "no_revision.yaml"
    config_path.write_text('model_id: "test-model"\ndataset_path: "data.jsonl"\n')

    config = load_config(str(config_path))
    assert config.revision is None


def test_flagship_config_requires_target_discovery():
    config = load_config("configs/granite_4_1_flagship.yaml")
    assert config.revision is None
    assert config.lora.target_modules_mode == "discover_required"


def test_load_config_parses_explicit_revision(tmp_path):
    (tmp_path / "data.jsonl").write_text("{}\n")
    config_path = tmp_path / "pinned.yaml"
    config_path.write_text(
        'model_id: "org/model"\n'
        "dataset_path: data.jsonl\n"
        "revision: abcdef0123456789abcdef0123456789abcdef01\n"
    )

    config = load_config(str(config_path))
    assert config.revision == "abcdef0123456789abcdef0123456789abcdef01"


def test_load_config_coerces_unquoted_numeric_revision(tmp_path):
    (tmp_path / "data.jsonl").write_text("{}\n")
    config_path = tmp_path / "numeric_revision.yaml"
    config_path.write_text('model_id: "org/model"\ndataset_path: data.jsonl\nrevision: 123456\n')

    config = load_config(str(config_path))
    assert config.revision == "123456"


def test_load_config_normalizes_empty_revision_to_none(tmp_path):
    (tmp_path / "data.jsonl").write_text("{}\n")
    empty = tmp_path / "empty_revision.yaml"
    empty.write_text('model_id: "org/model"\ndataset_path: data.jsonl\nrevision: ""\n')
    assert load_config(str(empty)).revision is None

    whitespace = tmp_path / "whitespace_revision.yaml"
    whitespace.write_text('model_id: "org/model"\ndataset_path: data.jsonl\nrevision: "   "\n')
    assert load_config(str(whitespace)).revision is None


def test_config_loads_safetensors_fields():
    config = load_config("configs/minicpm5_canary.yaml")
    assert config.runtime.save_safetensors is True
    assert config.runtime.allow_unsafe_serialization is False
    assert config.runtime.max_shard_size == "4GB"
    assert config.lora.target_modules_mode == "discover_required"


def test_config_loads_checkpoint_controls(tmp_path):
    # The relative `dataset_path` is resolved against the config file's
    # directory (per the gemini-code-assist fix), so the dataset file
    # must exist relative to tmp_path.
    dataset = tmp_path / "datasets" / "samples" / "tiny_sft.jsonl"
    dataset.parent.mkdir(parents=True)
    dataset.write_text("{}\n")

    config_path = tmp_path / "checkpoint_config.yaml"
    config_path.write_text(
        'model_id: "test-model"\ndataset_path: "datasets/samples/tiny_sft.jsonl"\nsave_steps: 12\nsave_total_limit: 3\nresume_from_latest_checkpoint: true\nresume_checkpoint_path: "adapters/run/checkpoint-12"\ndisk_free_warning_gb: 9\ncheckpoint_disk_buffer_gb: 4'
    )

    config = load_config(str(config_path))

    assert config.training.save_steps == 12
    assert config.training.save_total_limit == 3
    assert config.training.resume_from_latest_checkpoint is True
    assert config.training.resume_checkpoint_path == "adapters/run/checkpoint-12"
    assert config.runtime.disk_free_warning_gb == 9
    assert config.runtime.checkpoint_disk_buffer_gb == 4


def test_config_resolves_relative_dataset_path_against_config_dir(tmp_path, monkeypatch):
    """Relative `dataset_path` must resolve against the config file's
    directory, not the current working directory. This makes configs
    portable across environments.
    """
    # Place the config in one temp dir and the dataset in a sibling
    # temp dir; the CWD is somewhere else entirely.
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    dataset = data_dir / "my_dataset.jsonl"
    dataset.write_text("{}\n")

    config_path = config_dir / "exp.yaml"
    # Use a path that's relative to the config file's directory.
    config_path.write_text('model_id: "m"\ndataset_path: "../data/my_dataset.jsonl"\n')

    # Run the test from a different CWD to prove the config path
    # resolution is independent of the process working directory.
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    config = load_config(str(config_path))
    assert config.dataset_path == str(dataset.resolve())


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
    template = Path("configs/minicpm5_code_repair.yaml.example").read_text(encoding="utf-8")
    (tmp_path / "sample.jsonl").write_text('{"text": "example"}\n', encoding="utf-8")
    config_path = tmp_path / "code_repair.yaml"
    config_path.write_text(
        template.replace("../datasets/code_repair/splits/train.jsonl", "sample.jsonl"),
        encoding="utf-8",
    )

    config = load_config(str(config_path))

    assert config.revision == "156170697656c48f69915b33a2fb44110242187c"
    assert config.training.completion_only_loss is True
    assert config.training.learning_rate == 0.0001
    assert config.quantization.load_in_4bit is True
    assert config.lora.target_modules == []
    assert config.lora.target_modules_mode == "discover_required"
