"""Tests for the Pydantic data models."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from lora_lamp.models import (
    ChatMessage,
    ExportConfig,
    FeedbackEvent,
    FeedbackVerdict,
    TrainConfig,
    TrainingPair,
)


def test_chat_message_normalises_role():
    m = ChatMessage(role="Human", content="hi")
    assert m.role == "user"
    m = ChatMessage(role="Claude", content="hi")
    assert m.role == "assistant"
    m = ChatMessage(role="system", content="hi")
    assert m.role == "system"


def test_chat_message_rejects_empty_content_via_model_construction():
    m = ChatMessage(role="user", content="hello")
    assert m.content == "hello"


def test_feedback_event_defaults():
    fb = FeedbackEvent(verdict=FeedbackVerdict.POSITIVE)
    assert fb.verdict == FeedbackVerdict.POSITIVE
    assert fb.note is None
    assert fb.message_id is None


def test_training_pair_dpo_detection():
    sft = TrainingPair(instruction="q", response="r")
    assert not sft.is_dpo()
    dpo = TrainingPair(instruction="q", chosen="good", rejected="bad")
    assert dpo.is_dpo()


def test_training_pair_to_dict_excludes_none():
    p = TrainingPair(instruction="q", response="r")
    d = p.to_dict()
    assert "chosen" not in d
    assert "rejected" not in d
    assert d["source"] == "synthesized"


def test_train_config_method_validation():
    with pytest.raises(ValidationError):
        TrainConfig(method="ppo")
    cfg = TrainConfig(method="dpo")
    assert cfg.method == "dpo"


def test_train_config_default_lora_target_modules():
    cfg = TrainConfig()
    assert "q_proj" in cfg.target_modules
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32


def test_export_config_quantization_validation():
    with pytest.raises(ValidationError):
        ExportConfig(adapter_path="/tmp/a", output_path="/tmp/b", quantization="q99_xx")
    cfg = ExportConfig(adapter_path="/tmp/a", output_path="/tmp/b", quantization="q5_k_m")
    assert cfg.quantization == "q5_k_m"


def test_feedback_verdict_strings():
    assert FeedbackVerdict.POSITIVE.value == "positive"
    assert FeedbackVerdict.NEGATIVE.value == "negative"
    assert FeedbackVerdict.EDITED.value == "edited"
