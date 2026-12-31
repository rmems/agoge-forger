"""Regression tests for the checker only. The learner functions stay unfinished."""

import pytest
import torch
from sft import check_supervision


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("upcast", [True, False])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
def test_cross_entropy_precision(dtype, upcast, reduction):
    scores = torch.zeros(4, 8, dtype=dtype)
    scores[:, 0] = 5
    scores.requires_grad_()
    classes = torch.zeros(4, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(
        scores.float() if upcast else scores, classes, reduction=reduction
    )
    scores.grad = torch.autograd.grad(loss, scores)[0]

    check_supervision(scores, torch.nn.functional.one_hot(classes, num_classes=8).bool())


def test_checker_rejects_softmax_before_cross_entropy():
    scores = torch.zeros(4, 8, requires_grad=True)
    classes = torch.zeros(4, dtype=torch.long)
    loss = torch.nn.functional.cross_entropy(scores.softmax(dim=-1), classes)
    scores.grad = torch.autograd.grad(loss, scores)[0]

    with pytest.raises(AssertionError, match="raw logits"):
        check_supervision(scores, torch.nn.functional.one_hot(classes, num_classes=8).bool())
