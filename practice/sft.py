"""Complete the six TODOs, then run this file to check your implementation."""

import math

import torch
from torch import nn

PAD = 0
IGNORE = -100
VOCAB_SIZE = 8
INPUT_IDS = torch.tensor([[1, 2, 3, 4, PAD], [1, 5, 6, PAD, PAD]])
PROMPT_LENGTHS = torch.tensor([2, 1])
EXPECTED_LABELS = torch.tensor([[IGNORE, IGNORE, 3, 4, IGNORE], [IGNORE, 5, 6, IGNORE, IGNORE]])


def completion_labels(input_ids, prompt_lengths):
    # TODO: Mask prompt positions and padding with IGNORE. Keep token IDs elsewhere.
    raise NotImplementedError("completion_labels")


def causal_loss(logits, labels):
    # TODO: Align each position's logits with the next token, then compute cross-entropy.
    raise NotImplementedError("causal_loss")


def build_model():
    # TODO: Build a token embedding followed by a linear layer over the vocabulary.
    raise NotImplementedError("build_model")


def backward(loss):
    # TODO: Compute parameter gradients.
    raise NotImplementedError("backward")


def update(optimizer):
    # TODO: Apply the optimizer update.
    raise NotImplementedError("update")


def train(model, optimizer, input_ids, labels, steps):
    # TODO: Repeat zero-grad, forward, loss, backward and update for each step.
    raise NotImplementedError("train")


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
    assert causal_loss(peaks, labels).item() < 1e-4, "Check the shift and ignore index"

    model = build_model()
    assert isinstance(model, nn.Module)
    assert model(inputs).shape == uniform.shape
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)

    before = causal_loss(model(inputs), labels)
    backward(before)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    snapshot = [p.detach().clone() for p in model.parameters()]
    update(optimizer)
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), snapshot, strict=True))

    start = causal_loss(model(inputs), labels).item()
    train(model, optimizer, inputs, labels, steps=30)
    end = causal_loss(model(inputs), labels).item()
    assert end < start * 0.8, f"Expected the loss to fall from {start:.3f}, got {end:.3f}"
    print(f"All checks passed (loss {start:.3f} → {end:.3f})")


if __name__ == "__main__":
    check()
