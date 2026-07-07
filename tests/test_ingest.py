"""Tests for the chat history ingestors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lora_lamp.ingest import Ingestor


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return p


def test_ingest_jsonl_basic(tmp_path: Path):
    p = _write(tmp_path, "chat.jsonl", "\n".join([
        json.dumps({"role": "user", "content": "hi"}),
        json.dumps({"role": "assistant", "content": "hello!"}),
        json.dumps({"role": "user", "content": "what is 2+2?"}),
        json.dumps({"role": "assistant", "content": "4"}),
    ]))
    msgs = Ingestor(p).messages()
    assert len(msgs) == 4
    assert msgs[0].role == "user"
    assert msgs[1].content == "hello!"


def test_ingest_jsonl_skips_blank_lines_and_bad_json(tmp_path: Path):
    p = _write(tmp_path, "chat.jsonl", "\n".join([
        "",
        json.dumps({"role": "user", "content": "ok"}),
        "this is not json",
        json.dumps({"role": "assistant", "content": "yes"}),
    ]))
    with pytest.raises(ValueError, match="Invalid JSONL"):
        Ingestor(p).messages()


def test_ingest_csv(tmp_path: Path):
    p = _write(tmp_path, "chat.csv", "role,content\nuser,hi\nassistant,hello\n")
    msgs = Ingestor(p).messages()
    assert len(msgs) == 2
    assert msgs[0].role == "user"
    assert msgs[1].content == "hello"


def test_ingest_raw_text_log(tmp_path: Path):
    p = _write(
        tmp_path,
        "log.txt",
        "User: hi there\nAssistant: hello!\nUser: how are you?\nAssistant: good, thanks\n",
    )
    msgs = Ingestor(p).messages()
    assert len(msgs) == 4
    assert msgs[0].role == "user"
    assert msgs[1].role == "assistant"
    assert msgs[0].content == "hi there"


def test_ingest_openai_export(tmp_path: Path):
    payload = [{
        "id": "conv-1",
        "mapping": {
            "n1": {
                "message": {
                    "id": "m1",
                    "author": {"role": "user"},
                    "content": {"parts": ["hello"]},
                    "create_time": 1700000000,
                }
            },
            "n2": {
                "message": {
                    "id": "m2",
                    "author": {"role": "assistant"},
                    "content": {"parts": ["hi!"]},
                    "create_time": 1700000001,
                }
            },
        },
    }]
    p = _write(tmp_path, "conversations.json", json.dumps(payload))
    msgs = Ingestor(p).messages()
    assert len(msgs) == 2
    assert msgs[0].role == "user"
    assert msgs[0].content == "hello"
    assert msgs[1].content == "hi!"


def test_ingest_claude_export(tmp_path: Path):
    payload = [{
        "uuid": "c1",
        "chat_messages": [
            {"sender": "human", "text": "What's 1+1?", "uuid": "m1"},
            {"sender": "assistant", "text": "2", "uuid": "m2"},
        ],
    }]
    p = _write(tmp_path, "claude.json", json.dumps(payload))
    msgs = Ingestor(p).messages()
    assert len(msgs) == 2
    assert msgs[0].role == "user"
    assert msgs[0].content == "What's 1+1?"
    assert msgs[1].role == "assistant"


def test_ingest_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        Ingestor(tmp_path / "nope.json")


def test_ingest_generic_json_list(tmp_path: Path):
    p = _write(
        tmp_path,
        "msgs.json",
        json.dumps([
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]),
    )
    msgs = Ingestor(p).messages()
    assert len(msgs) == 2


def test_ingest_generic_json_dict_with_messages(tmp_path: Path):
    p = _write(
        tmp_path,
        "msgs.json",
        json.dumps({"messages": [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]}),
    )
    msgs = Ingestor(p).messages()
    assert len(msgs) == 2


def test_ingest_conversations_groups_correctly(tmp_path: Path):
    p = _write(
        tmp_path,
        "chat.jsonl",
        "\n".join([
            json.dumps({"role": "user", "content": "q1"}),
            json.dumps({"role": "assistant", "content": "a1"}),
            json.dumps({"role": "user", "content": "q2"}),
            json.dumps({"role": "assistant", "content": "a2"}),
        ]),
    )
    convs = Ingestor(p).conversations()
    assert len(convs) == 2
    assert convs[0][0].content == "q1"
    assert convs[1][1].content == "a2"


def test_ingest_feedback_extracts_thumbs_from_openai(tmp_path: Path):
    payload = [{
        "id": "conv-1",
        "feedback": [
            {"message_id": "m1", "rating": "thumbs_up", "text": "great"},
            {"message_id": "m2", "rating": "thumbs_down", "text": "meh"},
        ],
        "mapping": {
            "n1": {
                "message": {
                    "id": "m1",
                    "author": {"role": "assistant"},
                    "content": {"parts": ["answer"]},
                }
            }
        },
    }]
    p = _write(tmp_path, "conversations.json", json.dumps(payload))
    events = Ingestor(p).feedback()
    assert len(events) == 2
    assert events[0].verdict.value == "positive"
    assert events[1].verdict.value == "negative"
