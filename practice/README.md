# Completion-only SFT on CPU

Build a tiny next-token trainer in [sft.py](sft.py). It uses two padded sequences
of invented token IDs. Token zero is padding. Each row has a prompt length and
a short completion. The exercise runs on Linux with a CPU PyTorch wheel.

From the repository root, run:

```bash
OMP_NUM_THREADS=1 uv run --no-project --isolated --python 3.14 \
  --index https://download.pytorch.org/whl/cpu --with torch==2.12.0+cpu \
  practice/sft.py
```

uv may download Python and the CPU wheel and its dependencies on the first
run. Subsequent runs can use `--offline` after the environment is cached. This
exercise needs no model files or credentials.

1. Implement `completion_labels`. Copy the inputs, then use a position mask for
   each row's prompt length and another mask for the padding token.
2. Implement `causal_loss`. Match position zero's logits to position one's
   label and continue across each row. Cross-entropy takes one vocabulary vector
   per target and can ignore a designated label.
3. Implement `build_model`. The embedding and linear projection should produce
   one vocabulary-sized vector at each position.
4. Implement `backward` and `update`. Use PyTorch autograd and the supplied optimizer.
5. Implement `train`. Clear stale gradients before each forward pass. Use
   `model(inputs)` with the original token IDs. Pass the raw logits and the
   masked labels to the loss, then backpropagate before each optimizer update.
   Run exactly `steps` updates.

The script stops at the first unfinished function. Its checks cover mask shape
and values, next-token alignment, output shape, nonzero gradients, changed
parameters, gradient clearing, and a drop in loss on the fixed batch. The
checker counts optimizer updates in separate runs of 1 and 30 steps.

For contributors with the project dev dependencies installed,
`uv run pytest practice/test_checker.py -q` tests the checker independently
of the six exercise functions.

For the walkthrough from a local prototype through SFT and evaluation, see
the [offline completed-orders SQL lesson](https://github.com/rmems/agoge-forger/pull/243)
([tracking issue #240](https://github.com/rmems/agoge-forger/issues/240)).
