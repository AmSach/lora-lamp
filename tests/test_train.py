"""Tests for the trainer's contract — without requiring torch / peft / trl installed.

We verify that Trainer raises a clear error when deps are missing, and that
the configuration validation works.
"""

from __future__ import annotations

import pytest

from lora_lamp.models import TrainConfig, TrainingPair
from lora_lamp.train import Trainer


def _pair():
    return TrainingPair(instruction="Q", chosen="good", rejected="bad")


def test_trainer_raises_helpful_error_when_deps_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name in ("peft", "trl", "transformers"):
            raise ImportError(f"simulated missing {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="Training dependencies not installed"):
        Trainer([_pair()], TrainConfig())


def test_trainer_rejects_empty_pairs():
    with pytest.raises(ValueError, match="empty pair list"):
        Trainer([], TrainConfig())


def test_train_config_defaults_are_sensible():
    cfg = TrainConfig()
    assert cfg.method == "dpo"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.num_epochs == 3
    assert cfg.batch_size == 1
    assert cfg.grad_accum == 8
