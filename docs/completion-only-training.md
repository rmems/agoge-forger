# Frozen completion-only training

Set the flat YAML key `completion_only_loss: true` and `dataset_text_field: text`.
The default remains false, preserving full-sequence training. The example
`configs/minicpm5_code_repair.yaml.example` pins the MiniCPM5 base revision and
sets the pilot limit to 2,048 tokens. Copy it to a YAML config and replace both
required placeholders: `dataset_path` with an existing frozen export's
`splits/train.jsonl`, and `target_modules` with verified LoRA targets for the
pinned model revision. Missing datasets and empty targets are refused;
`discover_required` does not automatically discover targets during training.

The existing discovery command loads model weights. When ready to inspect, use
a local snapshot of revision `156170697656c48f69915b33a2fb44110242187c`:

```sh
uv run agoge inspect-lora-targets --model-id /path/to/pinned/local/snapshot --out reports/lora-targets.json
```

This command has no `--revision` option. Inspect the reported candidates and
copy the verified module names into `target_modules`. Targets have not been
populated or model compatibility verified by this template; the example does
not authorize or launch training.

Every row must carry exact pre-rendered `text` and `completion_start_char`, a
strict integer Unicode code-point offset into that text. The completion must be
nonempty. Keep `canonical_id`, `lineage_id`, and optional `group_id` on frozen
rows; preprocessing preserves these and other metadata. For example:

```json
{"canonical_id":"repair-1","lineage_id":"source-1","text":"Fix:\nanswer","completion_start_char":5}
```

The boundary comes from rendering; no separator search or prompt reconstruction
occurs. A fast tokenizer must provide reliable character offsets. A token that
crosses the boundary is refused. Prompt and added BOS tokens receive no loss;
all completion content and the terminal EOS receive loss. A terminal EOS is
added only if absent. Padding is masked by TRL's installed language-modeling
collator. Any completion content at token index zero is refused because it
lacks causal context, even if later content tokens could receive loss. A BOS
or actual prompt token can supply that context. Rows with no content targets
after causal shifting, unsupported added special tokens, or more than
`max_seq_length` tokens including EOS are refused
before trainer construction. Over-budget rows are dropped from the prepared
set; if none remain, construction fails. There is no truncation option in this path.

Caller-provided `labels`, `assistant_masks`, and `seq_lengths` are reserved and
refused to prevent overriding verified supervision. Input token IDs and completion
masks are regenerated from the exact text and declared boundary.

The trainer receives pretokenized IDs, internally derived labels (`-100` for
masked tokens), and a backwards-compatible completion mask with explicit
`SFTConfig.completion_only_loss=True`. Optional YAML `loss_type: chunked_nll`
is passed unchanged to TRL. On the locked TRL 1.4.0 stack it uses the same NLL
without materializing full-sequence `lm_head` logits; `activation_offloading: true`
offloads decoder activations. Default remains `loss_type: nll`. TRL rejects
unsupported combinations, including PEFT adapters on `lm_head` and Liger with
`chunked_nll`; choose compatible adapter targets or explicitly request `nll`.
If a different TRL version rewrites the requested mode during config or trainer
construction, Agoge fails with the requested/effective names and TRL version.
It does not silently accept an alias. Explicit labels also support TRL versions
that build labels during dataset preparation instead of in the collator.
Before trainer construction,
`completion_preprocessing.json` records the boundary unit, no-truncation policy,
row and supervised-target counts, maximum token length, and SHA-256 over the
prepared rows (including metadata). The ordinary run manifest retains the
resolved training configuration. After successful trainer construction,
`loss_selection.json` in the trainer output directory records `requested_loss_type`,
`effective_loss_type`, and `trl_version`. This records setup, not completed training
or measured GPU memory savings. Previously sealed reports are unchanged.
The preprocessing evidence file proves preprocessing only;
it is not evidence that a training run completed.

`tests/test_trainer_trl_api.py` uses a local tiny model and tokenizer to inspect
the actual trainer dataloader and execute one bounded CPU step, without Hub
downloads or production training.

For offline budget filtering before a new freeze, see
[completion admission](completion-admission.md).

The paired loss regression in `tests/test_trainer_trl_api.py` runs CPU forward and
backward only, from identical seed-53 tiny-model weights and completion/padding
masks, with and without decoder LoRA. It checks full logits for `nll`, no logits
for `chunked_nll`, finite losses/gradients, and parity (loss: rtol 1e-5, atol 1e-6;
gradients: rtol 1e-4, atol 1e-6). RTX 5080 behavior remains unverified. A GPU
comparison must pin identical base weights, frozen data, sequence lengths,
precision, adapter targets, batch/accumulation, seed and update schedule; compare
both modes and record peak allocated/reserved VRAM, throughput and any OOM.
Collect profiling separately from these measurements.
