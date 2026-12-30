"""Share the tiny offline model and tokenizer with the TRL API tests."""

import pytest
import torch

from tests.test_trainer_trl_api import config, model, tokenizer

__all__ = ["config", "model", "tokenizer"]


@pytest.fixture(autouse=True)
def fixed_cpu_seed(monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        yield
