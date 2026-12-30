"""Complete the six functions, then run this file to check your implementation."""

import math

import torch
from torch import nn

PAD = 0
IGNORE = -100
VOCAB_SIZE = 8
INPUT_IDS = torch.tensor([[1, 2, 3, 4, PAD], [1, 5, 6, PAD, PAD]])
PROMPT_LENGTHS = torch.tensor([2, 1])
EXPECTED_LABELS = torch.tensor([[IGNORE, IGNORE, 3, 4, IGNORE], [IGNORE, 5, 6, IGNORE, IGNORE]])


def completion_labels(input_ids, prompt_lengths) -> torch.Tensor:
    # Mask prompt positions and padding with IGNORE. Keep token IDs elsewhere.
    raise NotImplementedError(
        f"completion_labels: mask inputs of shape {tuple(input_ids.shape)} using prompt "
        f"lengths {prompt_lengths.tolist()}"
    )


def causal_loss(logits, labels) -> torch.Tensor:
    # Align each position's logits with the next token, then compute cross-entropy.
    raise NotImplementedError(
        f"causal_loss: align logits {tuple(logits.shape)} with labels {tuple(labels.shape)}"
    )


def build_model() -> nn.Module:
    # Build a token embedding followed by a linear layer over the vocabulary.
    raise NotImplementedError("build_model")


def backward(loss) -> None:
    # Compute parameter gradients.
    raise NotImplementedError(f"backward: compute gradients for loss {loss.item():.3f}")


def update(optimizer) -> None:
    # Apply the optimizer update.
    raise NotImplementedError(f"update: step the {type(optimizer).__name__} optimizer")


def train(model, optimizer, batch, steps) -> None:
    # Unpack (input_ids, labels), then repeat the training steps.
    raise NotImplementedError(
        f"train: run {steps} steps of {type(optimizer).__name__} on "
        f"{type(model).__name__} with inputs {tuple(batch[0].shape)}"
    )


def _seed_stale_gradients(model):
    # Make the first forward pass just as sensitive to stale gradients as later ones.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.grad = torch.ones_like(parameter)


def _require_cleared_gradients(model, forward):
    for param in model.parameters():
        if param.grad is not None and param.grad.ne(0).any():
            raise AssertionError(f"Clear gradients before training forward pass {forward}")


def _has_gradient(model):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def _matches_cross_entropy(scores, targets, gradient):
    # Match the log-softmax used by cross-entropy, including its rounding.
    precision = torch.promote_types(scores.dtype, torch.float32)
    expected = scores.log_softmax(dim=-1).to(precision).exp()
    expected[~targets.any(dim=-1)] = 0
    expected[targets] -= 1
    mean = expected / targets.sum()
    return torch.allclose(gradient, expected.to(gradient), atol=1e-6) or torch.allclose(
        gradient, mean.to(gradient), atol=1e-6
    )


def check_supervision(logits, targets):
    """Check the fixed batch's supervised positions and cross-entropy gradients."""
    gradient = logits.grad
    if gradient[~targets.any(dim=-1)].ne(0).any():
        raise AssertionError("Use the masked labels from the batch, including IGNORE")
    scores = logits.detach()
    # An upcast loss rounds only the final gradient back to the model's dtype.
    if scores.dtype in (torch.float16, torch.bfloat16) and _matches_cross_entropy(
        scores.float(), targets, gradient
    ):
        return
    if not _matches_cross_entropy(scores, targets, gradient):
        raise AssertionError(
            "Compute cross-entropy on raw logits with the masked next-token targets"
        )


class _LoopChecks:
    def __init__(self, model, batch, peaks):
        self.model = model
        self.batch = batch
        self.inputs = batch[0].clone()
        self.targets = peaks.gt(0)
        self.forwards = 0
        self.updates = 0
        self.logits = None

    def before_forward(self, module, args, kwargs):
        inputs = args[0] if args else next(iter(kwargs.values()), None)
        torch.testing.assert_close(inputs, self.inputs, msg="Pass the batch input IDs to the model")
        self.forwards += 1
        _require_cleared_gradients(module, self.forwards)

    def after_forward(self, _module, _inputs, logits):
        # Only a backward pass through this forward can populate logits.grad.
        self.logits = logits
        if logits.requires_grad:
            logits.retain_grad()

    def before_step(self, _optimizer, _args, _kwargs):
        if self.logits is None or self.logits.grad is None:
            raise AssertionError("Run a fresh forward and backward before each optimizer step")
        check_supervision(self.logits, self.targets)
        if not _has_gradient(self.model):
            raise AssertionError("Keep the parameter gradients until the optimizer step")
        self.logits = None
        self.updates += 1

    def run(self, optimizer, steps):
        model = self.model
        _seed_stale_gradients(model)
        with (
            model.register_forward_pre_hook(self.before_forward, with_kwargs=True),
            model.register_forward_hook(self.after_forward),
            optimizer.register_step_pre_hook(self.before_step),
        ):
            train(model, optimizer, self.batch, steps=steps)

        if self.updates != steps:
            raise AssertionError(f"Expected {steps} optimizer steps, got {self.updates}")


def check():
    torch.manual_seed(7)
    inputs = INPUT_IDS.clone()
    labels = completion_labels(inputs, PROMPT_LENGTHS)
    torch.testing.assert_close(inputs, INPUT_IDS)
    torch.testing.assert_close(labels, EXPECTED_LABELS)

    uniform = torch.zeros((*inputs.shape, VOCAB_SIZE))
    torch.testing.assert_close(causal_loss(uniform, labels), torch.tensor(math.log(VOCAB_SIZE)))
    peaks = uniform.clone()
    peaks[0, 1, 3] = peaks[0, 2, 4] = peaks[1, 0, 5] = peaks[1, 1, 6] = 20
    torch.testing.assert_close(
        causal_loss(peaks, labels),
        torch.tensor(0.0),
        atol=1e-4,
        rtol=0,
        msg="Check the shift and ignore index",
    )

    model = build_model()
    if not isinstance(model, nn.Module):
        raise TypeError("build_model should return an nn.Module")
    torch.testing.assert_close(tuple(model(inputs).shape), tuple(uniform.shape))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.0, weight_decay=0.0)

    before = causal_loss(model(inputs), labels)
    backward(before)
    torch.testing.assert_close(_has_gradient(model), True, msg="Expected a nonzero gradient")
    snapshot = [p.detach().clone() for p in model.parameters()]
    update(optimizer)
    changed = any(
        not torch.equal(p, old) for p, old in zip(model.parameters(), snapshot, strict=True)
    )
    torch.testing.assert_close(changed, True, msg="Expected an optimizer update")

    # Test the loop on the original weights, even if the first update solved the batch.
    with torch.no_grad():
        for parameter, old in zip(model.parameters(), snapshot, strict=True):
            parameter.copy_(old)
    start = before.item()
    for steps in (1, 30):
        _LoopChecks(model, (inputs, labels), peaks).run(optimizer, steps)
    end = causal_loss(model(inputs), labels).item()
    torch.testing.assert_close(
        end < start * 0.8, True, msg=f"Expected the loss to fall from {start:.3f}, got {end:.3f}"
    )
    print(f"All checks passed (loss {start:.3f} → {end:.3f})")


if __name__ == "__main__":
    check()
