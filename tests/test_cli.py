"""Tests for the Click CLI surface (without running real training)."""

from __future__ import annotations

import json
from pathlib import Path

from click.testing import CliRunner

from lora_lamp.cli import main


def test_cli_inspect_jsonl(tmp_path: Path):
    p = tmp_path / "chat.jsonl"
    p.write_text(
        "\n".join([
            json.dumps({"role": "user", "content": "hi"}),
            json.dumps({"role": "assistant", "content": "hello!"}),
        ]),
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", str(p)])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["message_count"] == 2
    assert payload["format"] == "jsonl"
    assert payload["sample"][0]["role"] == "user"


def test_cli_inspect_missing_file(tmp_path: Path):
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", str(tmp_path / "nope.json")])
    assert result.exit_code != 0


def test_cli_personalize_sft_path(tmp_path: Path, monkeypatch):
    """Test personalize in SFT mode (no teacher call needed) with --no-train."""
    p = tmp_path / "chat.jsonl"
    p.write_text(
        "\n".join([
            json.dumps({"role": "user", "content": "what's 1+1?"}),
            json.dumps({"role": "assistant", "content": "2"}),
            json.dumps({"role": "user", "content": "and 2+2?"}),
            json.dumps({"role": "assistant", "content": "4"}),
        ]),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    runner = CliRunner()
    result = runner.invoke(
        main,
        ["personalize", str(p), "--method", "sft", "--output", str(out), "--no-train", "--max-pairs", "10"],
    )
    assert result.exit_code == 0, result.output
    pairs_file = out / "pairs.jsonl"
    assert pairs_file.exists()
    lines = pairs_file.read_text(encoding="utf-8").strip().split("\n")
    assert len(lines) == 2


def test_cli_personalize_no_messages(tmp_path: Path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(main, ["personalize", str(p)])
    assert result.exit_code != 0


def test_cli_train_rejects_empty_pairs(tmp_path: Path):
    p = tmp_path / "empty.jsonl"
    p.write_text("", encoding="utf-8")
    runner = CliRunner()
    result = runner.invoke(main, ["train", str(p)])
    assert result.exit_code != 0
