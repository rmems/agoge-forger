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

Keep the original run configuration, frozen data and model revision. To
inspect the newest candidate, run `agoge run-status <run_dir> --format table`.
The default excludes legacy `.bin` adapters. For a trusted run that already
sets `allow_unsafe_serialization: true` in the flat YAML
(`config.runtime.allow_unsafe_serialization`), add `--allow-unsafe-serialization`
so status uses the same adapter policy as training.

- **Latest checkpoint.** With `resume_from_latest_checkpoint: true` and no
  explicit path, training quarantines incomplete checkpoints before selecting
  the latest remaining one. Status is read-only. Its `resume_checkpoint_path`
  can still name a checkpoint with malformed `trainer_state.json` that
  training will quarantine. If none remain, training starts fresh.
- **Readiness.** For a supported single-process CUDA run, look for
  `resume_ready: yes` at the intended step. A failed readiness check does
  not guarantee automatic fallback. For example, missing optimizer state
  can prevent a full continuation without disqualifying the adapter.
  Status cannot certify CPU-only or distributed RNG state. A distributed
  checkpoint with just per-rank RNG files reports `no` even if all ranks
  saved successfully. Use the manual checks below for those runs.
- **Explicit checkpoint.** If the newest candidate is incomplete, verify
  an older `checkpoint-N` directory directly. Set `resume_checkpoint_path`
  to that directory and `resume_from_latest_checkpoint: false`. An explicit
  path takes precedence and bypasses latest selection. The status command
  still inspects the newest candidate.

Before relying on a full continuation, check the chosen directory for readable
adapter weights and configuration, a `trainer_state.json` whose global step
matches `N`, and usable `optimizer.pt` and `scheduler.pt` for that step.

Keep the original launch configuration, including the number of processes
(world size). Verify usable random number generator (RNG) state in the chosen
checkpoint directory, including when you select an older checkpoint explicitly.

- For a single-process run on CPU or CUDA, verify that `rng_state.pth` is usable.
- For a distributed run, resume with the original world size and verify a
  usable `rng_state_<rank>.pth` for every rank in the resumed launch.

Missing RNG state can change the next updates. Changing the process count
can change both data partitioning and which RNG files Trainer reads. Treat
that as a changed experiment even if the step counter and optimizer are restored.

## Start a new training stage

Use a new run name and keep resume options disabled so the stage starts with a
fresh optimizer. A stage initialized from earlier weights needs to record the
parent model revision and, where applicable, the parent adapter digest. The
[experiment contract v2](../src/agoge_forger/eval/_experiment_contract_v2.py)
can describe a stacked run and its parent adapter pin. Executing an
adapter-initialized stage is follow-up work for
[RM-2804](https://linear.app/rpd-34/issue/RM-2804/experiment-isolate-the-effect-of-psychology-cpt-on-euthymia-responses).
