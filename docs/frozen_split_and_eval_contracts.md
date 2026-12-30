# Frozen split and evaluation contracts

Agoge freezes source-level task identity before any model-specific rendering or
tokenization. `SplitManifest` in `agoge_forger.data.split_contract` is the one
authoritative runtime schema. Its version is `agoge.split-manifest.v1`.

## Curated source requirements

The input is a local JSONL file from an explicitly named repository, immutable
revision, dataset version, and canonical repository-relative source path. The
local file may be a cache with a different basename; the recorded source path
is supplied explicitly and is never inferred from that local filename. Every
source record must contain:

- `canonical_id`: globally stable sample identity;
- `lineage_id`: identity shared by variants that must remain together; and
- pre-rendered `text`: the exact model-independent training content.

`group_id` is optional. When present, the complete group remains atomic. Exact
canonical content, lineage, and declared-group relationships are transitively
joined before split assignment. Identity field names can be overridden for a
versioned source that already has equivalent fields.

A new frozen source must use pre-rendered `text`. Agoge rejects `messages` and
`instruction`/`output` rows because downstream tokenizer templates and
serializers can render them differently. Binding the exact rendered text before
split assignment keeps canonical content identity and split membership
independent of the eventual model, tokenizer, and serializer.

Every non-blank source line must already be canonical JSON: the exact bytes of
the repository's canonical encoding (sorted keys, `,`/`:` separators with no
spaces, unescaped UTF-8) followed by a single LF, including on the last record.
Materialization rejects any other line, such as default `json.dumps` spacing,
unsorted keys, CRLF endings, or a missing final newline, with the offending
`<source_path>:<line>` coordinate before anything is published. This keeps each
member's recorded `raw_line_sha256` verifiable against the frozen artifact when
the source is not supplied. Canonicalize the source, commit it, and freeze again
with the new immutable `--source-revision`: the manifest records the revision as
supplied and does not check it against the local bytes, so retrying under the old
revision would pin a commit that holds the non-canonical lines. Blank and
whitespace-only lines are skipped; recorded coordinates keep the physical
one-based line number.

## Materialize one frozen snapshot

From an installed checkout:

```bash
uv run agoge freeze-split \
  --source /path/to/curated.jsonl \
  --source-path datasets/curated/sft.jsonl \
  --output-dir /path/to/new-snapshot \
  --source-repository rmems/synthetic-factory \
  --source-revision <immutable-commit> \
  --dataset-version <version> \
  --seed 20260830 \
  --salt <versioned-policy-salt>
```

Or call the library directly:

```python
from agoge_forger.data.split_contract import (
    SplitMaterializationSpec,
    SplitPolicy,
    materialize_split,
)

manifest = materialize_split(
    "/path/to/curated.jsonl",
    "/path/to/new-snapshot",
    SplitMaterializationSpec(
        source_repository="rmems/synthetic-factory",
        source_revision="<immutable-commit>",
        dataset_version="<version>",
        source_path="datasets/curated/sft.jsonl",
        split_policy=SplitPolicy(
            seed=20260830,
            salt="<versioned-policy-salt>",
            weights={"train": 80, "validation": 10, "held_out": 10},
        ),
    ),
)
```

The output directory must not exist. Agoge refuses to overwrite or silently
regenerate a frozen snapshot. The command writes:

```text
new-snapshot/
  splits/
    train.jsonl
    validation.jsonl
    held_out.jsonl
  split_manifest.json
  split_report.md
```

`--source-path` must be a canonical, confined POSIX-relative path such as
`datasets/curated/sft.jsonl`; absolute paths, drive-prefixed paths, backslashes,
and `.` or `..` traversal are rejected. The report states that exact source
path, source coverage, record counts, partition digests,
deterministic leakage guarantees, exclusions, and limitations. Semantic
near-duplicate detection is deliberately not claimed by the deterministic
gate.

## Validate and consume without re-splitting

Snapshot materialization currently requires Linux `renameat2` support for
atomic no-replace directory publication. The capability is checked before any
source or payload staging begins. Validation on platforms without safe
descriptor-relative traversal fails with a controlled diagnostic.

Validation normally creates short-lived verified copies beside the manifest,
optional source, and model artifact bundle so they remain on the same
filesystem. For read-only snapshot or artifact mounts, set
`AGOGE_VALIDATION_STAGING_DIR` to an existing writable directory. Validation
removes those temporary copies after use; it never edits the frozen inputs.
When validating an adapter or merged-model bundle, provision staging capacity
for all files named by its artifact index.

`validate_split_manifest(path, source_path=...)` verifies the source SHA-256,
the complete source-to-member mapping (using the recorded repository-relative
path for source coordinates), every materialized split digest and count, and all
cross-split leakage invariants. Omitting `source_path` still verifies the frozen
materialized artifacts and their recorded membership.

Training code can call
`load_frozen_dataset(manifest_path, "train", tokenizer)`, where `manifest_path`
is `/path/to/new-snapshot/split_manifest.json`. Evaluation plumbing can call
`iter_frozen_records(manifest_path, "held_out")`.
Both loaders verify and read recorded membership; neither computes a new split.
The dataset loader includes the exact manifest and selected-split digests in
the Hugging Face generator cache identity, so replacing files at the same path
cannot silently reuse stale Arrow membership.

Trainer and training-config wiring for frozen splits is **not shipped in this
PR**. `ExperimentConfig` still requires `dataset_path`; there is no
`split_manifest_path` / `split_name` training config surface yet.
CLI train and export paths construct `producer_provenance` (base model, immutable
revision, `training_split_manifest_sha256`, `training_split_name="train"`, and
`training_split_sha256`) from `config.model_id`, a content-addressed
`config.revision`, and freeze metadata beside `dataset_path`, or fail closed
before save. `write_artifact_index` still emits that object only when a caller
supplies it. Callers may use the freeze/validate/loader APIs above directly;
pinning a manifest into `ExperimentConfig` remains follow-on work.

Tokenizer and serializer statistics are immutable sidecars produced with
`write_token_statistics`. Callers must supply `TokenizerBinding` and
`SerializerBinding`; the writer rejects any mismatch between the declared spec
and the bound callable provenance before writing output. Each sidecar pins:

- the split-manifest SHA-256 and all three source-level split digests;
- model identity and immutable revision, plus tokenizer identity, immutable
  revision, and a SHA-256 derived from the bound implementation and canonical
  tokenizer state;
- serializer identity, version, and SHA-256; and
- per-split token and truncation counts.

Generating another model-specific sidecar never edits `split_manifest.json` or
any source-level split digest.

## Compose a matched-budget mixture

`compose_mixture` consumes already-frozen split snapshots plus tokenizer-revision
sidecars. It allocates per-source quotas that always sum to the accepted-token
budget with largest-remainder rounding, keeps lineage/group/content components
atomic, and refuses silent oversampling when a source cannot fill its quota. The
published mixture can contain fewer accepted tokens than the budget when a
source underfills; that shortfall is recorded and never taken from another
source.

Inputs must pin immutable source revisions and SHA-256 digests. All token
statistics and token ledgers in one composition must share the same model,
tokenizer, serializer, and `context_limit` pins. Lineage, canonical, group, and
content identities cannot cross `train` / `validation` / `held_out` or
experiment arms, including reserved identities from a previously materialized
arm.

```bash
uv run agoge compose-mixture \
  --spec /path/to/mixture-spec.json \
  --output-dir /path/to/new-mixture
```

```python
from agoge_forger.data.mixture_contract import (
    MixtureCompositionSpec,
    MixturePolicy,
    MixtureSourceSpec,
    compose_mixture,
)

manifest = compose_mixture(
    MixtureCompositionSpec(
        policy=MixturePolicy(
            seed=20260915,
            salt="matched-budget-v1",
            accepted_token_budget=1000,
            experiment_arm="F",
        ),
        sources=(
            MixtureSourceSpec(
                source_id="synthetic",
                provenance_class="SYNTHETIC_FACTORY",
                weight=1,
                split_manifest="synthetic/split_manifest.json",
                token_statistics="synthetic/token_stats.json",
                token_ledger="synthetic/token_ledger.json",
            ),
        ),
    ),
    "/path/to/new-mixture",
    spec_dir="/path/to",
)
```

The output directory must not exist. The command writes:

```text
new-mixture/
  mixture.jsonl
  mixture_manifest.json
  mixture_report.md
```

The mixture manifest records per-source example counts, accepted tokens,
quota shortfalls, exclusions, and artifact hashes. Re-running against identical
inputs is byte-identical. Underfilled sources are reported and never silently
oversampled.

## Minimal paired-evaluation foundation

`agoge_forger.eval.contract` defines the versioned
`agoge.evaluation-contract.v2` schema. It consumes the exact held-out IDs and
digest from the frozen split manifest. Validation fails closed when causal base
and SFT arms drift in logical task identity, tokenizer repository, revision, or
canonical-state SHA-256, serializer identity/hash, decoding settings, context
window, truncation policy, or scoring version. Version 1 contracts do not carry
the tokenizer-state digest and must be rebuilt as version 2 before measured
evaluation. Artifact validation additionally requires both adapter and merged SFT
bundles to prove they were produced from that exact manifest's `train`
artifact. Contract-relative paths use POSIX separators for relocation between
Windows and Unix systems, and absolute or drive-prefixed references are
rejected during schema validation.

When an artifact index carries `producer_provenance`, paired-eval validation
requires that provenance to match the contract's frozen train split. CLI train
and export derive that object from the pinned model revision and frozen train
split beside `dataset_path` (or from an adapter index on merge) and fail closed
when those digests are missing. Trainer-side settings such as
`trust_remote_code: false` and `runtime.save_safetensors: true` for
evaluation-eligible frozen runs are likewise not wired through config in this
PR. Legacy `dataset_path` training keeps its existing explicit
unsafe-serialization opt-in.

The executable canary is `agoge held-out-eval` / `run_held_out_eval`. It consumes
the frozen held-out membership, generates with Transformers from the base arm
then the SFT adapter or merged artifact, scores with the deterministic
scorer the contract names (see [Scorers](#scorers)), and publishes:

```text
eval/<run_name>/
  contract.json
  base/generations.jsonl
  base/metrics.json
  sft/generations.jsonl
  sft/metrics.json
  comparison.json
  regressions.jsonl
  report.md
```

A complete experiment/release directory can later be sealed as an
`agoge.reproducibility-bundle.v1` inventory and checked offline with
`agoge verify-bundle` (see [Reproducibility bundle schema](contracts/reproducibility_bundle.md)).
Verification hashes files and parses contracts; it does not load weights or
use the network.

Paired arms cannot drift in task IDs, serializer, decoding, or scoring version.
Heuristic or model-judge signals are not mixed into the objective verdict.

## Experiment contracts: v1 and v2

An experiment contract (`experiment-contract.json` beside a report) freezes
the knobs of a measured run before G0. `agoge_forger.eval.experiment_contract`
reads them through `parse_experiment_contract`, which dispatches on
`schema_version`; `load_experiment_contract`, `validate_experiment_contract`,
and the freeze writer `build_experiment_contract` all go through it, so a
contract is re-validated against its own version's schema before it is
written. `schema_version` is required for dispatch: a contract without it, or
with an unknown version, is rejected rather than guessed. Schema failures raise
`ExperimentContractError`, which lists every offending field by dotted path,
for example `self_generation.stop_rules: missing required field` or
`evaluation.arms[0].role: Input should be ...`. Cross-field rules report the
field they are about in the same form, for example
`training.init: 'stacked' requires a non-null model.parent_adapter`.

`agoge.experiment-contract.v1` is unchanged. The committed RM-760 and R2E-Gym
contracts stay v1 and keep validating; there is no migration and no reason to
rewrite them.

`agoge.experiment-contract.v2` keeps every v1 field with the same meaning and
adds what a multi-arm or self-generation experiment must pre-register:

| Field | Type | Notes |
| --- | --- | --- |
| `hypothesis` | non-empty string | The claim the run tests, written before G0. |
| `model.parent_adapter` | `{experiment_id, adapter_sha256}` or `null` | The adapter this run descends from (G1 for a G2 run). `adapter_sha256` is the parent's `adapter_model.safetensors` digest. |
| `training.init` | `fresh` or `stacked` | `stacked` requires a non-null `model.parent_adapter`. A fresh adapter may still name a parent whose outputs it trains on. |
| `dataset.self_generated_rows` | `{max_fraction_of_train, min_survival_rate_to_continue, provenance_required[]}` or `null` | Must be set exactly when `self_generation` is set. |
| `evaluation.arms[]` | `{arm_id, role, training_rows}`, at least two | `role` is `base`, `parent`, `treatment`, or `control`; `training_rows` is `none`, `base`, or `base_plus_self_generated`. Arm ids are unique. |
| `evaluation.runs` | integer ≥ 1 | Number of measured runs per arm. |
| `evaluation.interval` | `{method: "wilson", confidence}` | `0 < confidence < 1`. |
| `evaluation.paired_test` | `{method: "mcnemar", comparisons[]}` | Each comparison names two different declared arms as `treatment` and `control`. |
| `self_generation` | block or `null` | `seed_catalog` (`catalog_id`, `catalog_sha256`, `held_out_denylist_sha256`), `propose` (`proposer_arm`, `proposals_per_program`, sampling `decoding`), `verify_task` (`verifier_id`, `checks[]`), `solve` (`solver_arm`, `attempts`, `output_format`), `verify_solution` (`required_verdict`, `tests_untouched`, `hidden_cases_required`), `difficulty_band` (`metric`, `min_pass_rate` < `max_pass_rate`), `iterations`, `stop_rules[]`. Proposer and solver must be declared arms, and at least one arm must train on `base_plus_self_generated` rows; an arm that does requires this block. |

Every added field is required. The three nullable blocks
(`model.parent_adapter`, `dataset.self_generated_rows`, `self_generation`)
must still be written out as `null` when an experiment does not use them, so
an omission is never mistaken for a deliberate choice. Evaluation decoding
stays greedy as in v1; only `self_generation.propose.decoding` may sample.

The selfgen-repair-v1 design from #187 is kept as a draft at
`tests/fixtures/experiment-contract-v2/selfgen-v1-experiment-contract.json`
with its not-yet-known pins left as `<fill>`. The draft is rejected as-is and
validates once those placeholders are resolved; the tests resolve them in
memory and leave the file alone. The real contract is committed under its
report directory before G0.

### Scorers

The scoring version is part of the contract, so a result is only reproducible
against the scorer that produced it. Three objective scorers are registered in
`agoge_forger.eval.score`; none uses a heuristic or a model judge.

| Version | What it does | Use it for |
| --- | --- | --- |
| `exact-match-v1` | CRLF to LF, strip trailing whitespace, compare raw text. **Frozen**: its behavior never changes, so past results stay reproducible. | Re-running or auditing pre-existing experiments only. |
| `exact-match-v2` | `exact-match-v1` after unwrapping a markdown code fence that leads the reply (any language tag, backtick or tilde, applied to both sides). The first fenced block wins; text after it is ignored; an unterminated fence runs to the end; a reply that does not start with a fence is compared exactly as `exact-match-v1` would (leading blank lines included); CRLF, lone CR, and LF all count as line breaks when looking for the fence. | Tasks whose answer is a fixed expected text. |
| `doctest-v1` | Unwraps the fence as above, then runs `doctest` over the candidate module in a sandboxed subprocess (10 s wall clock, scrubbed environment, throwaway directory, POSIX resource limits, and an audit hook that denies sockets, process creation, and the imports that reach them). `correct` iff at least one example ran and every example passed. Records `n_examples`, `n_failed`, and `error` per task. | Code-repair tasks whose docstring examples are the spec. |

`doctest-v1` verdicts distinguish what the candidate can bring about from what it
cannot. Anything the candidate causes is `incorrect`: a syntax error, raising while
loading, malformed doctests (for example an unknown `# doctest:` directive), no
examples, a failed example, dropping/rewriting/moving an example from the reference
module, a timeout, killing its own worker, or tampering with the scoring harness.
`invalid` (excluded from accuracy, like an unsupported prompt) is reserved for what
the candidate cannot cause: a reference module with no usable examples, or a worker
that never started. A candidate that deliberately crashes or invalidates its own run
therefore counts as a failure, not a shrunk denominator. The example check compares
the exact `(source, expected output)` pairs the worker's runner actually ran, so an
example kept only in a nested function or other code `doctest` never visits does not
count; it exists because deleting or editing a failing doctest would otherwise pass.
A reference that does not parse or has no examples fails closed to `invalid` rather
than silently checking nothing.

The worker reports its result through a file in a parent-owned directory the sandbox
cannot write, stamped with a one-time token sent on stdin and written through
encoder/descriptor bindings captured before the candidate runs; a result missing the
token, with the wrong structure, or produced after the candidate rebound any harness
namespace is rejected. The sandbox is a guard against accidental and naive gaming (a
generated module that opens a socket, spawns a process, writes outside its directory,
or monkeypatches `json`/`doctest` to forge a pass), **not** a security boundary
against a determined attacker. Audit hooks in CPython are not a complete boundary: the
hook denies socket creation and use, process creation and signalling, `ctypes` loading,
writes outside the sandbox directory, and imports of the modules that reach those
facilities without an audit event (`socket`, `subprocess`, `_posixsubprocess`,
`ctypes`, `sqlite3`, `multiprocessing`, …). A denylisted name is refused in any dotted
component. `_imp.create_builtin` and `_imp.create_dynamic` apply that denylist and
then call the original loader, because `module_from_spec` does not raise an `import`
audit event; a denied name raises `ImportError` so an optional speedup import can fall
back, and every extension that is not denylisted still loads. The worker also drops
`os.mkfifo`/`os.mknod`. It does not stop code that digs the open descriptor or token
out of the worker's frames, in-process patching outside the snapshotted namespaces,
or loading a compiled extension module that is not on the import denylist. Run the
scorer inside a container or VM if the generations are adversarial.

**Future experiment contracts must name a scorer that is invariant to output
formatting** (`exact-match-v2`, `doctest-v1`, or a later one). `exact-match-v1` is
deprecated for new experiments: it scores a correct answer wrapped in a markdown
fence as wrong, which turned a formatting difference into a reported +0.625
improvement in RM-760 (#183). Existing contracts are not edited.

Select a scorer for a new run with `--scoring-version` on `agoge held-out-eval`
and `agoge g0-held-out-eval` (the default stays `exact-match-v1` so existing
invocations are unchanged). Re-score an existing bundle without regenerating, as a
clearly labelled post-hoc result, with:

```bash
uv run agoge rescore-held-out eval/<run_name> --scoring-version doctest-v1
# writes eval/<run_name>/comparison.doctest-v1.json; never overwrites a file
```

`rescore-held-out` refuses to run unless both generation files cover exactly the
`logical_task_ids` in the bundle's `contract.json`. The original `comparison.json` and the experiment contract are left as they are, so
several scorers can coexist next to each other. A post-hoc scorer is a diagnostic:
the pre-registered scorer's result remains the pre-registered conclusion.

## Local GPU canary (not run in CI)

CI covers contract guards, scoring, comparison outcomes, and a stubbed
generation loop. End-to-end Transformers generation against a real SFT artifact
needs a local GPU and a trained adapter whose `producer_provenance` matches the
frozen train split.

```bash
SPLIT_MANIFEST=~/agoge-data/splits/split_manifest.json
SFT_ARTIFACT=~/agoge-data/scratch/smoke/adapters/code-repair-canary
OUTPUT_DIR=eval/code-repair-canary
BASE_MODEL_ID=ibm-granite/granite-4.1-3b-base
BASE_REVISION=dacb9cb9157bec98e99b09f285c92a4d58405c96

uv run agoge held-out-eval \
  --split-manifest "$SPLIT_MANIFEST" \
  --sft-artifact "$SFT_ARTIFACT" \
  --output-dir "$OUTPUT_DIR" \
  --base-model-id "$BASE_MODEL_ID" \
  --base-revision "$BASE_REVISION" \
  --context-window 4096 \
  --max-new-tokens 128 \
  --seed 17 \
  --truncation-policy mark_unsupported
```

Use the same frozen `split_manifest.json` that trained the adapter. Do not
re-split after seeing results. `report.md` concludes improved, regressed,
mixed, null, or inconclusive. Close #100 only after a bounded local canary
produces valid scored paired outcomes (`n_scored > 0` on both arms) and the
bundle is inspected. A run whose tasks are all invalid or unsupported is not
sufficient.

## Prometheus consumer contract

`agoge consumer-contract` loads sample `messages` and instruction/input/output
JSONL through `normalize_row`, writes a provenance sidecar, and rejects
future-event leakage. It is a CPU-only compatibility gate: no tokenizer
download, no GPU, and no `HF_TOKEN`.

