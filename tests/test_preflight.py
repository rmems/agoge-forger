import json
import os
import re
from dataclasses import dataclass

import pytest

from agoge_forger.config import ExperimentConfig, QuantizationConfig, TrainingConfig
from agoge_forger.datasets import load_jsonl_dataset
from agoge_forger.train.core.filesystem import disk_usage_path
from agoge_forger.train.preflight import (
    BYTES_PER_GB,
    collect_disk_pressure_report,
    directory_size_bytes,
    estimate_training_risk,
    get_gpu_report,
    validate_dataset_text_field,
    validate_dataset_text_field_in_source,
    validate_lora_targets_exist,
    warn_on_disk_pressure,
)


class DummyModule:
    def named_modules(self):
        return [("q_proj", self), ("v_proj", self)]


class DummyConfig:
    def __init__(self, targets, mode):
        self.target_modules = targets
        self.target_modules_mode = mode


def test_lora_target_validation_fails_on_missing_targets():
    model = DummyModule()

    # explicit failing
    cfg = DummyConfig(["non_existent"], "explicit")
    with pytest.raises(ValueError, match="Explicit target module 'non_existent' does not exist"):
        validate_lora_targets_exist(model, cfg)

    # discover required without targets
    cfg = DummyConfig([], "discover_required")
    with pytest.raises(
        ValueError,
        match="target_modules_mode is discover_required but no target_modules were provided",
    ):
        validate_lora_targets_exist(model, cfg)

    # auto common works
    cfg = DummyConfig([], "auto_common")
    valid = validate_lora_targets_exist(model, cfg)
    assert set(valid) == {"q_proj", "v_proj"}


class NestedDummyModule:
    """Llama-shaped module tree: names are dotted paths, as torch ``named_modules`` yields."""

    def named_modules(self):
        names = [
            "",
            "model",
            "model.layers",
            "model.layers.0",
            "model.layers.0.self_attn",
            "model.layers.0.self_attn.q_proj",
            "model.layers.0.self_attn.k_proj",
            "model.layers.0.self_attn.v_proj",
            "model.layers.0.mlp",
            "model.layers.0.mlp.down_proj",
        ]
        return [(name, self) for name in names]


@pytest.mark.parametrize("mode", ["explicit", "discover_required"])
@pytest.mark.parametrize(
    "bogus", ["v_pro", "v_proj|k_proj", "proj", "down", "q_proj$", "elf_attn", ""]
)
def test_lora_target_validation_uses_peft_exact_or_dotted_suffix_matching(mode, bogus):
    # PEFT matches list targets only by exact name or ``.``-suffix; substrings and regexes
    # would pass preflight and then be silently dropped by get_peft_model. PEFT also skips
    # the root module (named ""), so an empty target must not match it.
    model = NestedDummyModule()
    cfg = DummyConfig(["q_proj", bogus], mode)
    if mode == "explicit":
        with pytest.raises(ValueError, match=f"Explicit target module '{re.escape(bogus)}'"):
            validate_lora_targets_exist(model, cfg)
    else:
        assert validate_lora_targets_exist(model, cfg) == ["q_proj"]


def test_lora_target_validation_accepts_leaf_and_dotted_suffix_targets():
    model = NestedDummyModule()
    targets = ["q_proj", "self_attn.v_proj", "mlp.down_proj", "model.layers.0.self_attn.k_proj"]
    for mode in ("explicit", "discover_required"):
        assert validate_lora_targets_exist(model, DummyConfig(targets, mode)) == targets


def test_dataset_text_field_validation_rejects_a_column_the_dataset_lacks():
    with pytest.raises(ValueError, match="dataset_text_field 'body' is not a column"):
        validate_dataset_text_field(["text"], "body")


def test_dataset_text_field_validation_accepts_a_present_column():
    assert validate_dataset_text_field(["text", "body"], "body") == "body"


@pytest.mark.parametrize(
    "row",
    [
        {"text": "User: hi\nAssistant: hello"},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"instruction": "Define JAX.", "output": "An autograd library."},
    ],
    ids=["plain_text", "messages", "instruction"],
)
def test_production_loader_always_yields_the_text_column(row, tmp_path):
    """Guard the loader contract the preflight check depends on.

    `normalize_row` collapses all three accepted row formats onto `text`, which
    is why any other `dataset_text_field` cannot resolve. Build the fixture
    through the real loader so this stays honest if normalization changes.
    """
    dataset_path = tmp_path / "rows.jsonl"
    dataset_path.write_text(json.dumps(row) + "\n")

    dataset = load_jsonl_dataset(str(dataset_path))

    assert "text" in dataset.column_names
    assert validate_dataset_text_field(dataset.column_names, "text") == "text"
    with pytest.raises(ValueError, match="Row normalization always produces 'text'"):
        validate_dataset_text_field(dataset.column_names, "body")


@pytest.mark.parametrize(
    "row",
    [
        {"text": "User: hi\nAssistant: hello"},
        {"messages": [{"role": "user", "content": "hi"}]},
        {"instruction": "Define JAX.", "output": "An autograd library."},
    ],
    ids=["plain_text", "messages", "instruction"],
)
def test_source_scan_agrees_with_the_loader_without_a_tokenizer(row, tmp_path):
    """The pre-model-load scan must accept exactly what the real loader accepts.

    `run_training` rejects a bad `dataset_text_field` from this scan *before*
    `load_base_model` runs, so a scan that disagreed with the loader would
    either abort valid runs or fail to spare an invalid one the GPU cost.
    """
    dataset_path = tmp_path / "rows.jsonl"
    dataset_path.write_text(json.dumps(row) + "\n")

    assert "text" in load_jsonl_dataset(str(dataset_path)).column_names
    assert validate_dataset_text_field_in_source(str(dataset_path), "text") == "text"


@pytest.mark.parametrize(
    ("second_row", "reason"),
    [
        ({"text": "b"}, "is missing"),
        ({"text": "b", "body": None}, "is missing"),
        ({"text": "b", "body": 7}, r"is not a string \(got int\)"),
    ],
    ids=["key_omitted", "explicit_null", "wrong_type"],
)
def test_source_scan_rejects_a_field_absent_from_a_later_row(second_row, reason, tmp_path):
    """A first-row-only check is not enough, and both holes cost a model load.

    With `dataset_text_field="body"`, a file whose first row carries `body` but
    whose second does not fails in two distinct ways downstream — Arrow raises
    `DatasetGenerationError` when the key is omitted, and TRL tokenizes a
    `None` when it is explicitly null. Both land after the model is resident.
    """
    dataset_path = tmp_path / "mixed.jsonl"
    dataset_path.write_text(
        json.dumps({"text": "a", "body": "a"}) + "\n" + json.dumps(second_row) + "\n"
    )

    # The name-only check cannot see it: row 1 supplies the column.
    assert validate_dataset_text_field(["text", "body"], "body") == "body"

    with pytest.raises(ValueError, match=f"Line 2: .*'body' {reason}"):
        validate_dataset_text_field_in_source(str(dataset_path), "body")


def test_only_completion_preflight_reserves_media_columns_on_later_rows(tmp_path):
    source = tmp_path / "rows.jsonl"
    row = {"text": "Prompt answer", "completion_start_char": 7}
    second = {**row, "images": ["inert-placeholder"]}
    source.write_text(json.dumps(row) + "\n" + json.dumps(second) + "\n")

    assert validate_dataset_text_field_in_source(str(source), "text") == "text"
    with pytest.raises(
        ValueError, match="Line 2: text-only completion rejects media fields.*images"
    ):
        validate_dataset_text_field_in_source(str(source), "text", completion_only_loss=True)


def test_source_scan_skips_blank_lines_and_rejects_an_empty_dataset(tmp_path):
    padded = tmp_path / "padded.jsonl"
    padded.write_text('\n\n{"text": "hello"}\n')
    assert validate_dataset_text_field_in_source(str(padded), "text") == "text"

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n")
    with pytest.raises(ValueError, match="contains no rows"):
        validate_dataset_text_field_in_source(str(empty), "text")


@pytest.mark.parametrize("output_exists", [False, True], ids=["fresh", "existing"])
def test_collect_disk_pressure_report_defaults_to_hf_cache_and_run_output(
    tmp_path, monkeypatch, output_exists
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cache = tmp_path / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    (cache / "blob.bin").write_bytes(b"x" * 32)
    output_root = tmp_path / "run-output"
    output = output_root / "run"
    # A sibling run under the same output root must not count toward this run.
    sibling = output_root / "other-run"
    sibling.mkdir(parents=True)
    (sibling / "adapter.bin").write_bytes(b"z" * 1000)
    if output_exists:
        output.mkdir()
        (output / "adapter.bin").write_bytes(b"y" * 17)
    config = ExperimentConfig(
        model_id="test-model", dataset_path="dataset.jsonl", output_dir="run-output"
    )

    report = collect_disk_pressure_report(config)

    assert report["paths"] == [
        {"path": str(cache), "exists": True, "size_gb": 32 / BYTES_PER_GB},
        {
            "path": str(output),
            "exists": output_exists,
            "size_gb": (17 if output_exists else 0) / BYTES_PER_GB,
        },
    ]


def test_collect_disk_pressure_report_uses_monitored_paths(tmp_path):
    hot_path = tmp_path / "huggingface"
    hot_path.mkdir()
    payload = hot_path / "blob.bin"
    payload.write_bytes(b"x" * 32)

    config = ExperimentConfig(
        model_id="test-model", dataset_path="dataset.jsonl", output_dir=str(tmp_path)
    )
    missing = str(tmp_path / "missing")
    report = collect_disk_pressure_report(config, monitored_paths=[missing, str(hot_path)])

    assert report["output_dir"] == str(tmp_path)
    assert report["paths"] == [
        {"path": missing, "exists": False, "size_gb": 0.0},
        {"path": str(hot_path), "exists": True, "size_gb": 32 / 1024**3},
    ]


def test_disk_usage_path_tracks_output_creation(tmp_path):
    output = tmp_path / "runs" / "adapter"
    assert disk_usage_path(str(output)) == "."
    output.parent.mkdir()
    assert disk_usage_path(str(output)) == str(output.parent)
    output.mkdir()
    assert disk_usage_path(str(output)) == str(output)


def test_collect_disk_pressure_report_handles_fresh_output_dir(tmp_path):
    fresh_output = tmp_path / "new-run" / "adapter"
    config = ExperimentConfig(
        model_id="test-model",
        dataset_path="dataset.jsonl",
        output_dir=str(fresh_output),
    )

    report = collect_disk_pressure_report(config, monitored_paths=[])

    assert report["output_dir"] == str(fresh_output)
    assert report["paths"] == []
    assert report["free_gb"] > 0


@dataclass(frozen=True)
class DiskPressureCase:
    free_bytes: int
    expected: tuple[str, ...] = ()


@pytest.mark.parametrize(
    "case",
    [
        DiskPressureCase(
            free_bytes=5 * 1024**3 // 4,
            expected=(
                (
                    "Disk preflight: only 1.25 GB free under {output_dir}; "
                    "configured warning threshold is 2.75 GB."
                ),
                (
                    "Disk preflight: free space 1.25 GB is below the checkpoint buffer "
                    "of 1.50 GB. Checkpoint saves may fail."
                ),
            ),
        ),
        DiskPressureCase(
            free_bytes=3 * 1024**3 // 2,
            expected=(
                (
                    "Disk preflight: only 1.50 GB free under {output_dir}; "
                    "configured warning threshold is 2.75 GB."
                ),
            ),
        ),
        DiskPressureCase(free_bytes=11 * 1024**3 // 4),
    ],
)
def test_disk_pressure_log_text_and_thresholds(tmp_path, monkeypatch, caplog, case):
    import logging
    from types import SimpleNamespace

    config = ExperimentConfig(
        model_id="test-model", dataset_path="dataset.jsonl", output_dir=str(tmp_path)
    )
    config.runtime.disk_free_warning_gb = 2.75
    config.runtime.checkpoint_disk_buffer_gb = 1.5
    monkeypatch.setattr(
        "agoge_forger.train.core.preflight.shutil.disk_usage",
        lambda _: SimpleNamespace(free=case.free_bytes),
    )

    with caplog.at_level(logging.INFO):
        report = warn_on_disk_pressure(config, monitored_paths=[])

    assert caplog.messages == [message.format(output_dir=tmp_path) for message in case.expected]
    assert report["free_gb"] == case.free_bytes / 1024**3


def test_get_gpu_report_uses_binary_gib_not_decimal_gb(monkeypatch):
    """16 GiB cards must report ~16.0 so the <=16.5 risk gate can fire.

    Dividing by 1e9 (decimal) would inflate the same card to ~17.18 and skip
    all local OOM warnings on the RTX 5080 path.
    """
    import torch

    sixteen_gib = 16 * BYTES_PER_GB

    class _Props:
        total_memory = sixteen_gib

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "Fake RTX 5080")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _idx: _Props())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)

    report = get_gpu_report()

    assert report["total_vram_gb"] == pytest.approx(16.0)
    assert report["allocated_vram_gb"] == pytest.approx(0.0)
    # Regression lock: decimal SI would be ~17.18
    assert report["total_vram_gb"] != pytest.approx(sixteen_gib / 1e9, abs=0.01)


def test_estimate_training_risk_warns_on_16gib_risky_config(caplog):
    import logging

    config = ExperimentConfig(
        model_id="test-model",
        dataset_path="dataset.jsonl",
        quantization=QuantizationConfig(load_in_4bit=False),
        training=TrainingConfig(batch_size=2, max_seq_length=4096),
    )
    gpu_report = {"total_vram_gb": 16.0}

    with caplog.at_level(logging.WARNING):
        estimate_training_risk(config, gpu_report)

    text = "\n".join(caplog.messages)
    assert "without load_in_4bit" in text
    assert "Batch size > 1" in text
    assert "max_seq_length > 2048" in text


def test_estimate_training_risk_skips_when_vram_above_gate(caplog):
    import logging

    config = ExperimentConfig(
        model_id="test-model",
        dataset_path="dataset.jsonl",
        quantization=QuantizationConfig(load_in_4bit=False),
        training=TrainingConfig(batch_size=2, max_seq_length=4096),
    )
    # Decimal-bug fake reading (~17.18) would skip the gate; binary 24 GiB
    # correctly stays silent.
    with caplog.at_level(logging.WARNING):
        estimate_training_risk(config, {"total_vram_gb": 24.0})

    assert not any("RISK:" in m for m in caplog.messages)


def test_directory_size_bytes_sums_nested_files(tmp_path):
    """Promoted from `_directory_size_bytes` for cleanup-run's byte accounting."""
    (tmp_path / "a.bin").write_bytes(b"x" * 10)
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "b.bin").write_bytes(b"y" * 25)

    assert directory_size_bytes(str(tmp_path)) == 35


def test_directory_size_bytes_counts_an_unreadable_file_as_zero(tmp_path, monkeypatch):
    """A file that vanishes mid-walk must not abort the whole size report."""
    (tmp_path / "readable.bin").write_bytes(b"z" * 8)
    (tmp_path / "gone.bin").write_bytes(b"z" * 100)
    real_getsize = os.path.getsize

    def flaky(path, *args, **kwargs):
        if str(path).endswith("gone.bin"):
            raise OSError("vanished")
        return real_getsize(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "getsize", flaky)

    assert directory_size_bytes(str(tmp_path)) == 8


def test_directory_size_bytes_of_an_empty_directory_is_zero(tmp_path):
    assert directory_size_bytes(str(tmp_path)) == 0


def test_directory_size_bytes_of_a_file_path_is_zero(tmp_path):
    target = tmp_path / "just-a-file.bin"
    target.write_bytes(b"x" * 16)
    assert directory_size_bytes(str(target)) == 0


def test_directory_size_bytes_can_count_a_symlink_as_the_link_itself(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"x" * 100)
    linked = tmp_path / "tree"
    linked.mkdir()
    (linked / "alias.bin").symlink_to(outside)

    assert directory_size_bytes(str(linked)) == 100
    assert (
        directory_size_bytes(str(linked), follow_symlinks=False)
        == (linked / "alias.bin").lstat().st_size
    )
