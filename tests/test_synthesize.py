"""Tests for the synthesizer (SFT and DPO pair generation, dedup, save)."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from lora_lamp.models import ChatMessage
from lora_lamp.synthesize import Synthesizer


def _msgs():
    return [
        ChatMessage(role="user", content="What is Python?"),
        ChatMessage(role="assistant", content="Python is a high-level programming language."),
        ChatMessage(role="user", content="How do I install it?"),
        ChatMessage(role="assistant", content="Download from python.org and run the installer."),
    ]


def test_synthesizer_sft_no_teacher_needed():
    s = Synthesizer(method="sft", max_pairs=10)
    pairs = s.synthesize(_msgs())
    assert len(pairs) == 2
    assert pairs[0].instruction == "What is Python?"
    assert pairs[0].response.startswith("Python")
    assert not pairs[0].is_dpo()


def test_synthesizer_dpo_with_mocked_teacher():
    s = Synthesizer(method="dpo", max_pairs=10)

    # Each call returns a distinct pair (different rejected) so the two
    # exchanges aren't deduped.
    responses = [
        json.dumps({
            "instruction": "Refined Q1",
            "chosen": "Better response 1",
            "rejected": "Worse response 1",
        }),
        json.dumps({
            "instruction": "Refined Q2",
            "chosen": "Better response 2",
            "rejected": "Worse response 2",
        }),
    ]

    def fake_call(prompt: str) -> str:
        return responses.pop(0)

    with patch.object(s, "_call_teacher", side_effect=fake_call):
        pairs = s.synthesize(_msgs())

    assert len(pairs) == 2
    assert all(p.is_dpo() for p in pairs)
    assert pairs[0].chosen == "Better response 1"
    assert pairs[1].chosen == "Better response 2"
    assert pairs[0].source == "synthesized:dpo"


def test_synthesizer_dpo_handles_markdown_fences():
    s = Synthesizer(method="dpo", max_pairs=10)

    responses = [
        "```json\n" + json.dumps({
            "instruction": "Q1", "chosen": "A1", "rejected": "B1"
        }) + "\n```",
        "```json\n" + json.dumps({
            "instruction": "Q2", "chosen": "A2", "rejected": "B2"
        }) + "\n```",
    ]

    def fake_call(prompt: str) -> str:
        return responses.pop(0)

    with patch.object(s, "_call_teacher", side_effect=fake_call):
        pairs = s.synthesize(_msgs())
    assert len(pairs) == 2
    assert pairs[0].chosen == "A1"
    assert pairs[1].chosen == "A2"


def test_synthesizer_dpo_handles_invalid_json():
    s = Synthesizer(method="dpo", max_pairs=10)

    def fake_call(prompt: str) -> str:
        return "no json here, sorry"

    with patch.object(s, "_call_teacher", side_effect=fake_call):
        pairs = s.synthesize(_msgs())
    assert pairs == []


def test_synthesizer_dpo_dedupes_near_identical():
    s = Synthesizer(method="dpo", max_pairs=10)

    def fake_call(prompt: str) -> str:
        return json.dumps({
            "instruction": "Same question",
            "chosen": "Same answer",
            "rejected": "Same bad answer",
        })

    msgs = _msgs() * 3  # 12 messages → 6 exchanges, all dedupe to 1
    with patch.object(s, "_call_teacher", side_effect=fake_call):
        pairs = s.synthesize(msgs)
    assert len(pairs) == 1


def test_synthesizer_invalid_method():
    with pytest.raises(ValueError, match="method must be"):
        Synthesizer(method="rlhf")


def test_synthesizer_empty_input():
    s = Synthesizer(method="sft")
    assert s.synthesize([]) == []


def test_synthesizer_scores_longer_exchanges_higher():
    s = Synthesizer(method="sft", max_pairs=10)
    long_exchange = [
        ChatMessage(role="user", content="x" * 100),
        ChatMessage(role="assistant", content="y" * 200),
    ]
    short_exchange = [
        ChatMessage(role="user", content="hi"),
        ChatMessage(role="assistant", content="yo"),
    ]
    pairs = s.synthesize(long_exchange + short_exchange)
    assert len(pairs) == 2
    assert pairs[0].score >= pairs[1].score


def test_synthesizer_save_jsonl(tmp_path):
    s = Synthesizer(method="sft", max_pairs=5)
    pairs = s.synthesize(_msgs())
    out = s.save_jsonl(pairs, tmp_path / "subdir" / "pairs.jsonl")
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2
    obj = json.loads(lines[0])
    assert obj["instruction"]
    assert obj["response"]
