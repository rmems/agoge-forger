# Completed orders from prototype to independent check

## Runnable offline lesson

Count completed orders for every customer, in customer ID order, including
customers with zero completions. All rows are invented. The lesson was checked
with CPython 3.14.10 and uses its bundled SQLite and standard library.

From the repository root with CPython 3.14.10 already installed:

```sh
uv run --offline --no-python-downloads --no-project --python 3.14.10 python docs/examples/completed_orders.py
```

Use [the fixture](examples/completed_orders.py) to follow these steps.

1. Read `PROTOTYPE` and predict what happens to customer 2, who has no orders.
   The left join produces a row with NULL order columns. The `WHERE` predicate
   discards that row because NULL does not equal `'completed'`.
2. In `REPAIRED`, the status predicate is part of the join condition. That
   preserves the customer row. Count `o.order_id` so a NULL placeholder
   contributes zero. Customer 1 has three orders and two completions.
3. Compare the full ordered result with `reference`, which counts statuses
   directly in Python from the original records. Write a simpler version of
   `reference` independently, then rerun both cases and verify exact agreement
   with the fixed expected rows.
4. After writing the repair, inspect the held-back variation. Customer 3 has
   only a canceled order. A repair that adds `OR o.order_id IS NULL` to
   `WHERE` saves customer 2 but still drops customer 3.

Replay artifact for the next contributor: save stdout as `completed-orders.json`
outside the checkout. Its expected contents are:

```json
{"practice": {"prototype": [[1, 2]], "repaired": [[1, 2], [2, 0]], "reference": [[1, 2], [2, 0]]}, "held_back": {"prototype": [[1, 2]], "repaired": [[1, 2], [2, 0], [3, 0]], "reference": [[1, 2], [2, 0], [3, 0]]}}
```

If the repair returns `[2, 1]`, look for `COUNT(*)` counting the synthetic
join row. The cases do not distinguish two customers with positive counts
from a repair that accidentally aggregates both together. Add such a case
when extending the exercise. Explain from memory why moving the predicate
changes which customers survive and why the column count matters.

## Fixture-only handoff to Agoge

The published lesson, including its held-back variant and oracle, is teaching
material. Keep it out of scored holdouts. The following traces a hypothetical
new family through the existing interfaces.

| Stage | Existing entry point and evidence | Lesson boundary |
| --- | --- | --- |
| Factory intake | [Synthetic Data Factory intake #567](https://github.com/rmems/synthetic-factory/issues/567) and [factory entry point #516](https://github.com/rmems/synthetic-factory/issues/516) | An eligible sibling needs documented rights, an immutable source revision and stable canonical, lineage and family identifiers. Quarantine a sibling with unknown rights before export. |
| Token admission | `agoge admit-completions`, implemented by [admit_completions](../src/agoge_forger/data/completion_admission.py) and covered by [admission tests](../tests/test_completion_admission.py). See the [admission contract](completion-admission.md). | A training candidate supplies pre-rendered `text` and `completion_start_char` with the saved tokenizer. An over-budget sibling is recorded in `decisions.jsonl` and omitted from `admitted.jsonl`. Token admission does not establish rights. |
| Frozen split | `agoge freeze-split` and [split materialization](../src/agoge_forger/data/split_materialize.py). See [CLI tests](../tests/test_freeze_split_cli.py). | Keep all variants of a family together with common lineage/group metadata. Keep evaluator answers and hidden tests outside the training export. |
| Training | `agoge train-qlora` in [the training CLI](../src/agoge_forger/_cli_train.py), with [completion encoding](../src/agoge_forger/train/sft/completion.py) and [QLoRA configuration tests](../tests/test_qlora.py). | The existing code-repair path is a compatibility reference. This lesson supplies no trainable SQL corpus or adapter. |
| Evaluation | `agoge g0-held-out-eval` and `agoge held-out-eval` in [the evaluation CLI](../src/agoge_forger/_cli_eval.py), with [comparison tests](../tests/test_held_out_compare.py). | These existing canary commands do not run this SQLite oracle. SQL scorer and role-prompted evaluation integration are planned work. |

## Planned training and evaluation

Pin the base revision, tokenizer files, LoRA targets, frozen split digests,
environment and seeds before running. In a toy completion-only batch, prompt,
answer, EOS and pad token IDs `[11, 42, 2, 0]` give labels
`[-100, 42, 2, -100]`. After the causal shift, two targets contribute to loss.
Losses of 0.8 for the answer and 0.4 for EOS average to 0.6. Padding and prompt
labels are ignored. In a real run, inspect the trainable LoRA parameters and
optimizer update, save the adapter, and verify a clean reload against the same
pinned base. A successful reload establishes compatibility.

Before tuning, freeze the evaluator and record untouched and role-prompted
base results. Compare an adapted arm with the same inference settings, tools
and attempt budget. Review paired results by task ID so a gain on one task
cannot hide a regression on another. In a made-up example, fail → pass is a
gain, pass → fail is a regression, and pass → pass is a tie. An aggregate
with one gain and one regression can stay flat. Track uncertainty, latency
and peak VRAM when measured. See the [frozen evaluation contract](frozen_split_and_eval_contracts.md),
[Peira #19](https://github.com/rmems/peira/issues/19) and
[Porukka #253](https://github.com/rmems/porukka/issues/253).

For a future reproduction, keep permissions, hashes, config, seeds and logs
with the run. Record limitations and which artifacts can be shared. The only
executed result here is the offline SQLite fixture.
