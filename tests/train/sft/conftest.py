"""Share the tiny offline model and tokenizer with the TRL API tests."""

import random

import numpy as np
import pytest
import torch
from transformers import trainer

from tests.test_trainer_trl_api import config, model, tokenizer

__all__ = ["config", "model", "tokenizer"]


@pytest.fixture(autouse=True)
def fixed_cpu_seed(monkeypatch):
    monkeypatch.setenv("ACCELERATE_USE_CPU", "true")
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()

    def seed_cpu(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed)

    # Trainer's standard seed helper also reseeds accelerator generators.
    monkeypatch.setattr(trainer, "set_seed", seed_cpu)
    try:
        with torch.random.fork_rng(devices=[]):
            seed_cpu(1234)
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
