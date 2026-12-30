"""One offline SFT optimizer step on a provenance-validated local split."""

import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast

from agoge_forger.artifacts.producer_provenance import producer_provenance_from_config
from agoge_forger.config import load_config
from agoge_forger.datasets import load_jsonl_dataset
from agoge_forger.split_contract import (
    canonical_json_bytes,
    validate_split_manifest,
)
from agoge_forger.train.trainer import _build_sft_trainer, _build_training_args
from datasets import config as datasets_config

FIXTURE_REVISION = "0123456789abcdef0123456789abcdef01234567"


def _freeze_fixture(tmp_path):
    source = tmp_path / "rows.jsonl"
    rows = [
        {
            "canonical_id": f"sample-{index}",
            "lineage_id": f"lineage-{index}",
            "text": f"question {index} answer",
            "completion_start_char": len(f"question {index} "),
        }
        for index in range(24)
    ]
    source.write_bytes(b"".join(canonical_json_bytes(row) + b"\n" for row in rows))
    output = tmp_path / "frozen"
    agoge = Path(sys.executable).with_name("agoge.exe" if sys.platform == "win32" else "agoge")
    subprocess.run(
        [
            str(agoge),
            "freeze-split",
            "--source",
            str(source),
            "--source-path",
            source.name,
            "--output-dir",
            str(output),
            "--source-repository",
            "local/smoke-fixture",
            "--source-revision",
            FIXTURE_REVISION,
            "--dataset-version",
            "smoke-v1",
            "--seed",
            "7",
            "--salt",
            "smoke-v1",
        ],
        check=True,
    )
    manifest_path = output / "split_manifest.json"
    manifest = validate_split_manifest(manifest_path, source_path=source)
    train_path = output / manifest.splits["train"].path
    return train_path


def _tiny_model_and_tokenizer():
    vocab = {
        token: index
        for index, token in enumerate(
            ["[UNK]", "[PAD]", "[EOS]", "question", "answer", *(str(i) for i in range(24))]
        )
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]"
    )
    model = AutoModelForCausalLM.from_config(
        LlamaConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )
    return model, tokenizer


def test_cpu_training_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    monkeypatch.setattr(datasets_config, "HF_DATASETS_CACHE", tmp_path / "dataset-cache")
    train_path = _freeze_fixture(tmp_path)
    yaml = tmp_path / "smoke.yaml"
    yaml.write_text(
        f"model_id: local-smoke-fixture\nrevision: '{FIXTURE_REVISION}'\n"
        f"dataset_path: {train_path.relative_to(tmp_path).as_posix()}\n"
        "dataset_text_field: text\nseed: 7\nbf16: false\n"
        "completion_only_loss: true\nmax_seq_length: 16\n"
        "batch_size: 1\ngradient_accumulation_steps: 1\ngradient_checkpointing: false\n",
        encoding="utf-8",
    )
    config = load_config(str(yaml))
    provenance = producer_provenance_from_config(config)
    assert provenance.training_split_name == "train"

    torch.manual_seed(7)
    model, tokenizer = _tiny_model_and_tokenizer()
    dataset = load_jsonl_dataset(config.dataset_path, tokenizer)
    args = _build_training_args(config, str(tmp_path / "output"))
    args.use_cpu = True
    args.max_steps = 1
    args.save_strategy = "no"
    args.report_to = []
    trainer = _build_sft_trainer(model, dataset, tokenizer, args)
    labels = trainer.train_dataset[0]["labels"]
    assert labels == [-100, -100, tokenizer.convert_tokens_to_ids("answer"), tokenizer.eos_token_id]

    weights = model.get_input_embeddings().weight
    before = weights.detach().clone()
    result = trainer.train()
    assert result.global_step == 1
    assert math.isfinite(result.training_loss)
    assert not torch.equal(before, weights)

    with train_path.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="digest|SHA-256|sha256"):
        producer_provenance_from_config(config)
