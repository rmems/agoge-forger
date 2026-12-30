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


def _check_loop(model, optimizer, batch, steps):
    _seed_stale_gradients(model)
    forwards = updates = 0

    def check_gradients(module, _inputs):
        nonlocal forwards
        forwards += 1
        _require_cleared_gradients(module, forwards)

    def count_step(_optimizer, _args, _kwargs):
        nonlocal updates
        updates += 1

    with (
        model.register_forward_pre_hook(check_gradients),
        optimizer.register_step_post_hook(count_step),
    ):
        train(model, optimizer, batch, steps=steps)

    if updates != steps:
        raise AssertionError(f"Expected {steps} optimizer steps, got {updates}")
    if forwards < steps:
        raise AssertionError("Call model(inputs) for each training step")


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
    has_gradient = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    torch.testing.assert_close(has_gradient, True, msg="Expected a nonzero gradient")
    snapshot = [p.detach().clone() for p in model.parameters()]
    update(optimizer)
    changed = any(
        not torch.equal(p, old) for p, old in zip(model.parameters(), snapshot, strict=True)
    )
    torch.testing.assert_close(changed, True, msg="Expected an optimizer update")

    start = causal_loss(model(inputs), labels).item()
    for steps in (1, 30):
        _check_loop(model, optimizer, (inputs, labels), steps)
    end = causal_loss(model(inputs), labels).item()
    torch.testing.assert_close(
        end < start * 0.8, True, msg=f"Expected the loss to fall from {start:.3f}, got {end:.3f}"
    )
    print(f"All checks passed (loss {start:.3f} → {end:.3f})")


if __name__ == "__main__":
    check()
