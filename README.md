# Agoge Forger

[![CodeFactor grade](https://www.codefactor.io/repository/github/rmems/agoge-forger/badge)](https://www.codefactor.io/repository/github/rmems/agoge-forger)

Agoge Forger is a Python/PyTorch-first post-training research platform for reproducible SFT, evaluation, checkpoints, experiment manifests, and Hugging Face model releases. It is designed for local RTX 5080 development with Transformers, TRL, PEFT, and bitsandbytes.

To follow a supervised run, start with the [SFT training loop](src/agoge_forger/train/sft/trainer.py)
and the [guide to masks, checkpoints and run manifests](docs/sft_training_layout.md).
Keep historical scoring and report reproduction on the existing `eval/` commands
until [Peira](https://github.com/rmems/peira) matches their results and CLI behavior.
Use Peira for independent benchmarks.

## Repository boundaries

Agoge owns training, evaluation, checkpoints, manifests, and releases. It consumes versioned inputs rather than duplicating other repositories:

| Responsibility | Owner |
| --- | --- |
| Synthetic generation and public-dataset admission | [`rmems/synthetic-factory`](https://github.com/rmems/synthetic-factory) |
| Real engineering trajectories and SFT/DPO datasets | [`rmems/operation-prometheus`](https://github.com/rmems/operation-prometheus) |
| Custom CUDA kernels and GPU-performance investigations | [`rmems/blackwell-kernel-lab`](https://github.com/rmems/blackwell-kernel-lab) |
| Terraform, cloud jobs, costs, and provider runbooks | [`rmems/Dioscuri-Cloud`](https://github.com/rmems/Dioscuri-Cloud) |

There are no first-party CUDA, Rust, Julia, JAX, or cloud-infrastructure implementation trees in this repository.

## CPU practice and smoke test

Start with the [completion-only PyTorch exercise](practice/README.md). Its
standalone CPU setup installs a CPU PyTorch wheel and uses a local token batch.
The [offline completed-orders SQL walkthrough](docs/completed-orders-lesson.md)
traces an example from a prototype through the SFT and evaluation interfaces.

Run the offline SFT smoke test on **Linux** with Python 3.14. The `freeze-split`
step requires a temporary filesystem that supports `renameat2(RENAME_NOREPLACE)`.
If necessary, set `TMPDIR` to a directory on a compatible filesystem. The locked
project environment can install CUDA libraries, but this test uses a tiny,
randomly initialized model on CPU.

```bash
uv sync --python 3.14 --locked --extra dev
just train-smoke
```

The smoke test freezes a local fixture using the Agoge CLI, validates the
training split provenance, checks the completion mask, and verifies one
optimizer update. It also checks that provenance validation rejects a modified
split. It needs no downloaded model or credentials.

## RTX 5080 training

Follow the [RTX 5080 training guide](docs/rtx5080_local_training.md) to prepare a
GPU run. Treat [the MiniCPM5 canary](configs/minicpm5_canary.yaml) as a GPU template.
It ships with sample rows, an unset revision, and empty LoRA targets. Keep the
[frozen snapshot](docs/frozen_split_and_eval_contracts.md) intact. Leave
`split_manifest.json` at the snapshot root and point your run config at the
train file inside `splits/`.

```yaml
dataset_path: /path/to/snapshot/splits/train.jsonl
```

Pin `revision` to the immutable base-model commit. The inspection commands have
no `--revision` flag, so pass a local model snapshot of that exact commit. LoRA
discovery loads weights. For example, to inspect the
[MiniCPM5 code-repair revision](docs/completion-only-training.md), run

```bash
uv run agoge check-torch
model_snapshot=/path/to/snapshots/156170697656c48f69915b33a2fb44110242187c
uv run agoge model-metadata --model-id "$model_snapshot"
uv run agoge inspect-lora-targets --model-id "$model_snapshot"
```

Copy verified module names into `target_modules`. Keep `trust_remote_code`
disabled unless the architecture has been explicitly reviewed. Once the run
config is ready, start training with

```bash
uv run agoge train-qlora --config /path/to/prepared-gpu-canary.yaml
```

The canary is `openbmb/MiniCPM5-1B-Base`; the measured flagship is `ibm-granite/granite-4.1-3b-base`. The recorded RM-760 run compares G0 (untouched base) with G1 (base plus one frozen code-repair SFT) on 16 held-out tasks. The three scorers disagree, so read them side by side:

| Scorer | G0 | G1 | Delta | Improved / regressed / tied |
| --- | ---: | ---: | ---: | ---: |
| `exact-match-v1` (pre-registered) | 0/16 | 10/16 | +0.625 | 10 / 0 / 6 |
| `exact-match-v2` (fence-normalized, post hoc) | 10/16 | 10/16 | 0.000 | 2 / 2 / 12 |
| `doctest-v1` (post hoc) | 11/16 | 10/16 | −0.0625 | 2 / 3 / 11 |

The pre-registered `exact-match-v1` conclusion is **improved**, but the whole v1 delta is markdown-fence formatting (G0 fenced 16/16 replies, G1 0/16), not repair ability; under the format-invariant scorers the arms are indistinguishable at n=16. The pre-registered result is in [`reports/granite-4.1-first-sft/rm760-code-repair-v1-rm760-20260914/report.md`](reports/granite-4.1-first-sft/rm760-code-repair-v1-rm760-20260914/report.md); the post hoc re-score is #192 (#183). New measured runs still pin an immutable Hub revision and complete the compatibility, split, and evaluation contracts before inspecting results.

## Using just

The root [`justfile`](justfile) wraps the common commands as short recipes. `just` is a
separate dev tool, not a project dependency. Install it with `cargo install just`,
`brew install just`, `dnf install just`, or `uv tool install rust-just`.

```bash
just                       # list every recipe with a one-line description
just setup                 # uv sync --python 3.14 --frozen --extra dev
just ci                    # the full PR quality gate, in CI order
just test -k split -q      # extra arguments pass through to pytest
just help train-qlora      # uv run agoge train-qlora --help
just train-smoke            # verify the CPU SFT path offline
just train /path/to/prepared-gpu-canary.yaml --run-id run_001
just agoge run-status --help   # any other agoge command
```

Recipes marked `[CUDA]` in `just --list` (`train`, `train-lora`, `eval`,
`eval-g0`, `eval-smoke`) need a GPU and model weights. On a GPU host, run the suite as
`CUDA_VISIBLE_DEVICES= just test` (see `tests/test_consumer_contract.py`). The
`Makefile` targets still work; each one now calls the `just` recipe of the same name.

## Artifact model

`checkpoint-*` directories are trainer recovery snapshots. The adapter saved at `adapters/<run_name>` is the LoRA output for continued PEFT work. The merged model under `merged/<run_name>` is the single final artifact to ship or evaluate as a standalone model.

Every training run records a reproducibility manifest, GPU telemetry, and artifact digests. Safetensors is the default artifact format; path validation rejects traversal before model, dataset, adapter, checkpoint, and output paths are used.

Optional **bounded CUDA profile windows** are off unless you pass `--profile-window` or `AGOGE_PROFILE_WINDOW`. See [Bounded CUDA profiling windows](docs/cuda_profiling_windows.md) and [F0 correlation markers](docs/contracts/f0_correlation_markers.md). The profiler is not a requirement for ordinary Agoge runs.

## Inspect run readiness

Before resuming or exporting, ask a run directory what it is actually ready for:

```bash
agoge run-status adapters/<run_name>
agoge run-status adapters/<run_name> --format table
agoge run-status adapters/<run_name> --merged-dir merged/<custom_name>
agoge run-status adapters/<run_name> --allow-unsafe-serialization
```

The default `--format json` report, for a run with two checkpoints, a saved
adapter, and an exported merge (absolute paths shortened, some fields elided):

```json
{
  "schema_version": 1,
  "run_name": "demo_run",
  "checkpoints": {
    "valid_count": 2,
    "steps": [50, 100],
    "latest_step": 100,
    "latest_path": "adapters/demo_run/checkpoint-100"
  },
  "final_adapter": { "present": true, "path": "adapters/demo_run" },
  "merged_model": { "present": true, "path": "merged/demo_run" },
  "base_model": "openbmb/MiniCPM5-1B-Base",
  "resume": {
    "ready": true,
    "checkpoint_path": "adapters/demo_run/checkpoint-100"
  },
  "export": {
    "ready": true,
    "source_path": "adapters/demo_run",
    "source_kind": "final_adapter"
  }
}
```

How to read it:

- `resume.checkpoint_path` is exactly the snapshot `agoge train-qlora` would pick up with `resume_from_latest_checkpoint: true`.
- `export.source_path` is exactly what `agoge export-final-model` would merge, and `source_kind` says which kind it is: `final_adapter` means the run-root adapter, `checkpoint` means the latest valid `checkpoint-N`.
- `checkpoints.valid_count` counts only checkpoints that pass the validity rules — a `checkpoint-N` directory holding both `trainer_state.json` and a safetensors adapter. A half-written snapshot is not counted.
- `merged_model` probes the conventional `merged/<run_name>` sibling of `adapters/<run_name>`, or exactly `--merged-dir` when you pass it. `"present": false` means "not exported yet", not an error.
- Legacy `.bin` adapters read as absent and not ready under the safetensors-only policy, until `--allow-unsafe-serialization` is passed.
- The exit code is `0` for any inspectable directory, including one where nothing is ready yet. It is non-zero when the path is missing, is not a directory, contains `..`, cannot resolve a `~user` home, or inspection hits a permission/I/O failure while building the report.

The report does not materialize tensor payload data, so it needs no GPU or
network. It does use the installed PyTorch restricted `weights_only` unpickler
to inspect bounded, memory-mapped `optimizer.pt`, `scheduler.pt`, and
`rng_state.pth` metadata. Transformers' NumPy compatibility globals are enabled
only while validating `rng_state.pth`; legacy `adapter_model.bin` inspection
still requires `--allow-unsafe-serialization`. Keep the locked PyTorch version
current with upstream security patch releases before inspecting untrusted run
directories, because `weights_only` reduces pickle risk but is not equivalent
to the non-executable `safetensors` format.

## GGUF export

Use `agoge merge-adapter` for an explicit adapter and its pinned base, or
`agoge export-final-model` for a run directory. Keep the merged model for
verification. GGUF conversion is a separate manual step.

Check that llama.cpp implements the model's forward pass before running its
`convert_hf_to_gguf.py` on the merged directory. Replace `RUN_NAME` with your
exported run's name and set `--outfile` explicitly.

```bash
mkdir -p gguf
python /path/to/llama.cpp/convert_hf_to_gguf.py merged/RUN_NAME --outfile gguf/RUN_NAME.gguf
```

Keep all conversion output outside `merged/RUN_NAME`. An extra file inside the
merged directory makes its inventory differ from `artifact_index.json` and
causes artifact verification to fail. Unsupported architectures, especially
custom hybrids or state-space variants, can fail conversion or produce a file
that the runtime cannot load. Verify the result with llama.cpp before
distributing it.

## Chat completions migration

Agoge removed `agoge_forger.providers` and its exports `ChatCompletionsClient`,
`ChatCompletionsConfig`, and `InferenceResult`. For external chat completions,
use a standalone OpenAI-compatible client in your application. Configure that
client with your endpoint's base URL and model, and update callers to read the
client's response format.

## Reclaim run disk

`checkpoint-*` trees are trainer recovery snapshots. Once a run has produced a final adapter or a merged model they are dead weight, and `save_total_limit` only caps them *during* training. After exporting, prune them:

```bash
agoge export-final-model --run-dir adapters/<run_name> --out-dir merged/<run_name>
agoge cleanup-run adapters/<run_name> --dry-run   # lists candidates, deletes nothing
agoge cleanup-run adapters/<run_name>
agoge cleanup-run adapters/<run_name> --keep-latest 1   # leave one resume point
agoge cleanup-run adapters/<run_name> --format json | jq .bytes_reclaimed
```

Always look at `--dry-run` first: it reports every candidate directory and the estimated bytes reclaimed without touching the filesystem.

How it protects you:

- It refuses to delete anything unless a final adapter or a merged model already exists, because otherwise the checkpoints are the only recoverable artifact. `--force` overrides that and says plainly what becomes unrecoverable.
- Only directories named `checkpoint-<step>` are ever candidates, so the final adapter, tokenizer files, `artifact_index.json`, the `runs/<run_name>/` manifests, and `merged/<run_name>` are out of reach by construction.
- `--keep-latest N` keeps the N newest *valid* checkpoints. A half-written snapshot from a crashed run never occupies one of those slots — it is reclaimable garbage, not a resume point.
- A symlinked run directory is refused — every path component is checked — and a symlinked or bind-mounted `checkpoint-*` entry is skipped rather than followed.

**Run cleanup before publishing an evaluation contract, not after.** The artifact index written at the end of training hashes every file in the run directory, checkpoints included, and the evaluation contract requires the index to match the files actually present. So when a checkpoint was actually removed, an existing `artifact_index.json` is rewritten over the survivors — which changes its `sha256` and invalidates any contract already pinning it. A run where nothing was deleted leaves the index byte-identical. `artifact_index_rewritten` in the report says whether that happened. A run with no index is cleaned without inventing one. An index that already exists is rebuilt whether or not it carried sealed provenance, so it never keeps listing files cleanup just deleted. A rewrite that fails is reported under `failed` with a non-zero exit rather than passing silently.

## Held-out base-vs-SFT canary

After a frozen split and an SFT adapter or merged artifact exist, compare base and SFT on the same held-out membership:

```bash
SPLIT_MANIFEST=/path/to/split_manifest.json
SFT_ARTIFACT=adapters/code-repair-canary
OUTPUT_DIR=eval/code-repair-canary
BASE_MODEL_ID=ibm-granite/granite-4.1-3b-base
BASE_REVISION=dacb9cb9157bec98e99b09f285c92a4d58405c96

uv run agoge held-out-eval \
  --split-manifest "$SPLIT_MANIFEST" \
  --sft-artifact "$SFT_ARTIFACT" \
  --output-dir "$OUTPUT_DIR" \
  --base-model-id "$BASE_MODEL_ID" \
  --base-revision "$BASE_REVISION" \
  --context-window 4096
```

See [Frozen split and evaluation contracts](docs/frozen_split_and_eval_contracts.md) for the bundle layout and local GPU steps. `smoke-eval` remains a toy hardcoded-prompt check and is not this harness.

## Verify a reproducibility bundle offline

A sealed experiment directory can be checked without network access or loading
weights. The command hashes membership, validates the run manifest, locked
config, frozen split, artifact indexes, and both evaluation arms, then prints a
machine-readable verdict:

```bash
uv run agoge verify-bundle /path/to/bundle
uv run agoge verify-bundle /path/to/bundle --format table
```

Unknown schema versions, truncated JSON, extra or missing files, mutated
digests, duplicate or path-escaping inventory entries, and unsafe symlinks fail
closed with exit `1`. See [Reproducibility bundle schema](docs/contracts/reproducibility_bundle.md).

## Validation

To enable pre-commit hooks in a fresh clone, run these commands from the
repository root. The Ruff hook uses the version pinned in the dev extra.

```bash
uv sync --python 3.14 --locked --extra dev
uv run pre-commit install
```

Run the project checks manually before submitting a pull request.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src/agoge_forger
uv run pytest tests/
```

The root Docker image is a CPU/smoke image. It installs from the locked dependency graph, runs as a non-root user, and never bakes in `HF_TOKEN`.

## Optional CUDA profile windows

Ordinary `train-qlora` does not start a profiler. To capture one bounded
forward/backward/optimizer window and emit joinable markers:

```bash
AGOGE_RUN_ID=run_minicpm5_profile_001 \
AGOGE_PROFILE_WINDOW=train:1-1 \
uv run agoge train-qlora --config /path/to/prepared-gpu-canary.yaml
```

See [Bounded CUDA profiling windows](docs/cuda_profiling_windows.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
