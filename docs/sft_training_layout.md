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
A checkpoint with readable adapter weights and trainer metadata can still
lack the state needed for an equivalent continuation.

- For latest-checkpoint resume, run `agoge run-status <run_dir> --format table`.
  Match the run's serialization setting so both commands select the same
  checkpoint. The default excludes legacy `.bin` adapters. For a trusted run
  that already sets `allow_unsafe_serialization: true` in the flat YAML
  (`config.runtime.allow_unsafe_serialization`), add `--allow-unsafe-serialization`.
  Confirm that `resume_ready` is `yes` and that `resume_checkpoint_path` is
  the checkpoint you intend to use. If selection finds none, SFT starts fresh.
- For an explicit path, check that directory directly. The status command
  reports on the latest valid checkpoint, which may be a different one.
  Verify that `optimizer.pt`, `scheduler.pt` and the random number generator
  state are usable at the selected step. A single-process Trainer saves
  `rng_state.pth`. A distributed Trainer saves `rng_state_<rank>.pth` for
  each process. Missing RNG state can change the next updates even when the
  step counter and optimizer are restored.

## Start a new training stage

Use a new run name and keep resume options disabled so the stage starts with a
fresh optimizer. A stage initialized from earlier weights needs to record the
parent model revision and, where applicable, the parent adapter digest. The
[experiment contract v2](../src/agoge_forger/eval/_experiment_contract_v2.py)
can describe a stacked run and its parent adapter pin. Executing an
adapter-initialized stage is follow-up work for
[RM-2804](https://linear.app/rpd-34/issue/RM-2804/experiment-isolate-the-effect-of-psychology-cpt-on-euthymia-responses).
