"""Compare CPU checkpoint recovery with the same uninterrupted SFT run."""

from copy import deepcopy
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from transformers import TrainerCallback

from agoge_forger.train.sft import trainer as sft
from agoge_forger.train.sft.trainer import _build_sft_trainer
from datasets import Dataset
from datasets import config as datasets_config
from tests.test_trainer_trl_api import completion_args


def test_resume_preserves_completion_loss_and_optimizer(config, model, tokenizer, tmp_path):
    rows = Dataset.from_list(
        [
            {"text": "hello world agoge", "completion_start_char": 12},
            {"text": "hello world[UNK]", "completion_start_char": 6},
        ]
    )

    def trainer_for(path):
        options = completion_args(config, path)
        options.max_steps = 3
        options.save_steps = 1
        options.save_strategy = "steps"
        options.per_device_train_batch_size = 1
        return _build_sft_trainer(deepcopy(model), rows, tokenizer, options)

    reference = trainer_for(tmp_path / "reference")
    resumed = trainer_for(tmp_path / "resumed")
    for trainer in (reference, resumed):
        assert trainer.train_dataset["completion_mask"][:] == [[0, 0, 1, 1], [0, 1, 1]]

    reference.train()
    checkpoint = tmp_path / "reference" / "checkpoint-1"
    assert (checkpoint / "optimizer.pt").is_file()
    resumed_steps = []

    class RecordResumedSteps(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            resumed_steps.append(state.global_step)

    resumed.add_callback(RecordResumedSteps())
    resumed.train(resume_from_checkpoint=str(checkpoint))
    assert resumed_steps == [1, 2]

    def losses(trainer):
        return [row["loss"] for row in trainer.state.log_history if "loss" in row]

    assert len(losses(reference)) == 3
    assert losses(resumed) == losses(reference)
    assert {int(state["step"]) for state in resumed.optimizer.state.values()} == {3}
    torch.testing.assert_close(
        resumed.model.state_dict(), reference.model.state_dict(), rtol=0, atol=0
    )


@pytest.mark.parametrize("resume", [True, False])
def test_run_training_forwards_selected_checkpoint(config, monkeypatch, tmp_path, resume):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(datasets_config, "HF_DATASETS_CACHE", tmp_path / "cache")
    source = tmp_path / "rows.jsonl"
    source.write_text('{"text":"hello world"}\n', encoding="utf-8")
    config.dataset_path = str(source)
    config.dataset_text_field = "text"
    config.output_dir = str(tmp_path)
    config.training.resume_from_latest_checkpoint = resume

    checkpoint = tmp_path / config.run_name / "checkpoint-7"
    checkpoint.mkdir(parents=True)
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "trainer_state.json").write_text('{"global_step":7,"train_batch_size":1}')
    save_file({"weight": torch.ones(1)}, checkpoint / "adapter_model.safetensors")

    # Keep checkpoint discovery and the orchestration real. Stop at the Trainer boundary.
    trainer = Mock()
    for name in (
        "check_cuda_available",
        "get_gpu_report",
        "estimate_training_risk",
        "warn_on_disk_pressure",
        "_prepare_peft_model",
        "_finalize_training_run",
    ):
        monkeypatch.setattr(sft, name, Mock(return_value=None))
    monkeypatch.setattr(sft, "gpu_identity", dict)
    monkeypatch.setattr(sft, "load_base_model", Mock(return_value=(object(), None)))
    monkeypatch.setattr(sft, "_build_sft_trainer", Mock(return_value=trainer))

    sft.run_training(config)

    trainer.train.assert_called_once_with(
        resume_from_checkpoint=str(checkpoint) if resume else None
    )
