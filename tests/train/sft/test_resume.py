"""Compare CPU checkpoint recovery with the same uninterrupted SFT run."""

from copy import deepcopy

import torch
from transformers import TrainerCallback

from agoge_forger.train.sft.trainer import _build_sft_trainer
from datasets import Dataset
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
