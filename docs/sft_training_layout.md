# Supervised fine-tuning code

The `train-lora` and `train-qlora` commands both run the loop in
[`train/sft/trainer.py`](../src/agoge_forger/train/sft/trainer.py). The loop
checks the JSONL before loading the model, prepares the adapter and dataset,
builds the TRL trainer, resolves the resume checkpoint and publishes the result.

- [`train/sft/completion.py`](../src/agoge_forger/train/sft/completion.py) owns
  encoding and supervision masks for completion-only examples.
- [`validation/sft.py`](../src/agoge_forger/validation/sft.py) checks the
  configured text column and rejects media fields on the completion-only path.
- [`models/adapters.py`](../src/agoge_forger/models/adapters.py) prepares LoRA
  adapters for models loaded with or without quantization.
- [`train/core/`](../src/agoge_forger/train/core/) handles resource checks,
  telemetry session lifetime, adapter publication and run manifests.

## Resume an interrupted run

Use the original run configuration and point `resume_checkpoint_path` at a
valid checkpoint, or set `resume_from_latest_checkpoint` to select a valid
checkpoint from the run directory. SFT hands the selected checkpoint to TRL.
Checkpoint selection can accept adapter weights and trainer metadata even when
optimizer or scheduler state is missing. For latest-checkpoint resume, run
`agoge run-status <run_dir> --format table` and verify the selected path and
`resume_ready`. If latest checkpoint selection finds none, SFT starts fresh.
For an explicit checkpoint, verify that `optimizer.pt` and `scheduler.pt`
are present and usable at that path before relying on full state restoration.

## Start a new training stage

Use a new run name and keep resume options disabled so the stage starts with a
fresh optimizer. A stage initialized from earlier weights needs to record the
parent model revision and, where applicable, the parent adapter digest. The
[experiment contract v2](../src/agoge_forger/eval/_experiment_contract_v2.py)
can describe a stacked run and its parent adapter pin. Executing an
adapter-initialized stage is follow-up work for
[RM-2804](https://linear.app/rpd-34/issue/RM-2804/experiment-isolate-the-effect-of-psychology-cpt-on-euthymia-responses).
