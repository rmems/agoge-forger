"""Exercise offline admission through the installed console entry point."""

import json
import os
import subprocess  # nosec B404 - exercises the installed CLI with synthetic fixtures.
import sys
from hashlib import sha256
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from agoge_forger.train.completion import completion_tokens


@pytest.fixture
def admission_tokenizer(tmp_path):
    vocabulary = {
        "[UNK]": 0,
        "[EOS]": 1,
        "Prompt": 2,
        "café": 3,
        "French": 4,
        "for": 5,
        "coffee?": 6,
    }
    backend = Tokenizer(WordLevel(vocabulary, "[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(  # nosec B106 - vocabulary markers, not credentials.
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    directory = tmp_path / "tokenizer"
    tokenizer.save_pretrained(directory)
    return directory, tokenizer


def admission_args(source, tokenizer_dir, output, budget):
    return [
        str(Path(sys.executable).with_name("agoge")),
        "admit-completions",
        "--source",
        str(source),
        "--tokenizer-dir",
        str(tokenizer_dir),
        "--output-dir",
        str(output),
        "--max-seq-length",
        str(budget),
    ]


def run_command(args):
    return subprocess.run(  # nosec B603 - fixed installed entry point, no shell.
        args,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
        capture_output=True,
        text=True,
        check=False,
    )


def run_admission(source, tokenizer_dir, output, budget=3):
    return run_command(admission_args(source, tokenizer_dir, output, budget))


def run_compact_admission(source, tokenizer_dir, output, budget):
    args = admission_args(source, tokenizer_dir, output, budget)
    return run_command(args + ["--completion-format", "search-replace-json-v1"])


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_entry_point_exact_budget_histogram_and_reproducibility(tmp_path, admission_tokenizer):
    directory, tokenizer = admission_tokenizer
    prompt = "Prompt French for coffee? "
    rows = [
        {
            "canonical_id": name,
            "lineage_id": "invented-vocabulary-tutor",
            "text": prompt + answer,
            "completion_start_char": len(prompt),
        }
        for name, answer in [("short", "café"), ("long", "café café"), ("eos", "café [EOS]")]
    ]
    source = tmp_path / "source.jsonl"
    write_rows(source, rows)
    before = source.read_bytes()
    output = tmp_path / "admitted"
    budget = 6
    result = run_admission(source, directory, output, budget)
    assert result.returncode == 0, result.stderr
    admitted = [json.loads(line) for line in (output / "admitted.jsonl").read_text().splitlines()]
    assert admitted == [rows[0], rows[2]]
    decisions = [json.loads(line) for line in (output / "decisions.jsonl").read_text().splitlines()]
    assert decisions == [
        {"source_line": 1, "tokens": 6, "decision": "admitted"},
        {"source_line": 2, "tokens": 7, "decision": "over_budget"},
        {"source_line": 3, "tokens": 6, "decision": "admitted"},
    ]
    report = json.loads((output / "admission_report.json").read_text())
    assert report["completion_format"] == "frozen-text-v1"
    assert report["token_length_histogram"] == {"6": 2, "7": 1}
    assert (report["source_rows"], report["admitted_rows"], report["over_budget_rows"]) == (3, 2, 1)
    expected_encoding = {
        "input_ids": [2, 4, 5, 6, 3, 1],
        "completion_mask": [0, 0, 0, 0, 1, 1],
        "labels": [-100, -100, -100, -100, 3, 1],
    }
    for row in admitted:
        assert completion_tokens(row, tokenizer, budget) == expected_encoding
    assert source.read_bytes() == before
    assert report["source_sha256"] == sha256(before).hexdigest()
    for name in ("admitted", "decisions"):
        assert (
            report[f"{name}_sha256"] == sha256((output / f"{name}.jsonl").read_bytes()).hexdigest()
        )
    second = tmp_path / "again"
    assert run_admission(source, directory, second, budget).returncode == 0
    for name in ("admitted.jsonl", "decisions.jsonl", "admission_report.json"):
        assert (second / name).read_bytes() == (output / name).read_bytes()
    assert run_admission(source, directory, output, budget).returncode == 1
    assert (output / "admitted.jsonl").read_text().count("\n") == 2


@pytest.mark.parametrize(
    "row",
    [
        {"text": "Prompt café", "completion_start_char": True},
        {"text": "Prompt café", "completion_start_char": 2},
        {"text": "Prompt café", "completion_start_char": 7, "labels": []},
        {"text": "Prompt ", "completion_start_char": 7},
    ],
)
def test_invalid_rows_abort_without_publishing(tmp_path, admission_tokenizer, row):
    directory, _ = admission_tokenizer
    source = tmp_path / "source.jsonl"
    write_rows(source, [{"text": "Prompt café", "completion_start_char": 7}, row])
    output = tmp_path / "admitted"
    result = run_admission(source, directory, output)
    assert result.returncode == 1
    assert not output.exists()
    assert "line 2" in result.stdout + result.stderr


def test_media_on_later_row_aborts_text_only_admission(tmp_path, admission_tokenizer):
    directory, _ = admission_tokenizer
    source = tmp_path / "source.jsonl"
    row = {"text": "Prompt café", "completion_start_char": 7}
    write_rows(source, [row, {**row, "images": ["inert-placeholder"]}])
    output = tmp_path / "admitted"
    result = run_admission(source, directory, output)
    assert result.returncode == 1
    assert "line 2: text-only completion" in result.stdout + result.stderr
    assert "images" in result.stdout + result.stderr
    assert not output.exists()


@pytest.mark.parametrize("field", ["image", "audio", "videos", "pixel_values", "attachments"])
def test_training_encoder_rejects_media_before_budget_filter(admission_tokenizer, field):
    _, tokenizer = admission_tokenizer
    row = {"text": "Prompt café", "completion_start_char": 7, field: ["inert-placeholder"]}
    with pytest.raises(ValueError, match=f"text-only completion rejects media fields.*{field}"):
        completion_tokens(row, tokenizer, 2)


def test_all_over_budget_is_a_valid_empty_admission(tmp_path, admission_tokenizer):
    directory, _ = admission_tokenizer
    source = tmp_path / "source.jsonl"
    write_rows(source, [{"text": "Prompt café café", "completion_start_char": 7}])
    output = tmp_path / "admitted"
    assert run_admission(source, directory, output, budget=2).returncode == 0
    assert (output / "admitted.jsonl").read_text() == ""
    assert json.loads((output / "admission_report.json").read_text())["over_budget_rows"] == 1


def test_empty_source_and_missing_tokenizer_fail(tmp_path, admission_tokenizer):
    directory, _ = admission_tokenizer
    source = tmp_path / "source.jsonl"
    source.write_text("\n")
    output = tmp_path / "admitted"
    assert run_admission(source, directory, output).returncode == 1
    assert not output.exists()
    assert run_admission(source, tmp_path / "missing", output).returncode == 1


def test_source_metadata_bytes_survive_admission(tmp_path, admission_tokenizer):
    directory, _ = admission_tokenizer
    raw = b'{"text":"Prompt caf\\u00e9","completion_start_char":7,"timestamp":1700000000.123456789}'
    source = tmp_path / "source.jsonl"
    source.write_bytes(raw)
    output = tmp_path / "admitted"
    assert run_admission(source, directory, output).returncode == 0
    assert (output / "admitted.jsonl").read_bytes() == raw + b"\n"


def test_admission_uses_training_pad_fallback(tmp_path, admission_tokenizer):
    from agoge_forger.models.tokenizer_setup import prepare_training_tokenizer

    directory, tokenizer = admission_tokenizer
    tokenizer.eos_token = tokenizer.unk_token
    tokenizer.save_pretrained(directory)
    row = {"text": "Prompt unseen", "completion_start_char": 7}
    with pytest.raises(ValueError, match="padding special token"):
        completion_tokens(row, prepare_training_tokenizer(tokenizer), 10)
    source = tmp_path / "source.jsonl"
    write_rows(source, [row])
    output = tmp_path / "admitted"
    result = run_admission(source, directory, output, 10)
    assert result.returncode == 1
    assert "special token" in result.stdout + result.stderr
    assert not output.exists()


@pytest.mark.parametrize("mutation_hook", ["_admit_rows", "sha256_file"])
def test_changed_source_aborts_publication(
    tmp_path, admission_tokenizer, monkeypatch, mutation_hook
):
    from agoge_forger.data import completion_admission

    directory, _ = admission_tokenizer
    source = tmp_path / "source.jsonl"
    write_rows(source, [{"text": "Prompt café", "completion_start_char": 7}])
    output = tmp_path / "admitted"
    original = getattr(completion_admission, mutation_hook)

    def change_after_work(*args):
        result = original(*args)
        if mutation_hook == "_admit_rows" or args[0].name == "admitted.jsonl":
            source.write_text("changed during admission\n")
        return result

    monkeypatch.setattr(completion_admission, mutation_hook, change_after_work)
    with pytest.raises(ValueError, match="source changed"):
        completion_admission.admit_completions(str(source), str(directory), str(output), 3)
    assert not output.exists()
