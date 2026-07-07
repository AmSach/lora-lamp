"""Tests for the exporter (stub + manifest + modelfile, no real GGUF)."""

from __future__ import annotations

import json
from pathlib import Path

from lora_lamp.export import Exporter
from lora_lamp.models import ExportConfig


def test_exporter_writes_stub_gguf_and_manifest(tmp_path: Path):
    # Fake adapter directory with a metadata file
    adapter = tmp_path / "fake_adapter"
    adapter.mkdir()
    (adapter / "training_metadata.json").write_text("{}")
    out = tmp_path / "model.gguf"

    cfg = ExportConfig(adapter_path=adapter, output_path=out, base_model="none")
    ex = Exporter(cfg)
    artifacts = ex.export()

    assert artifacts["gguf"] == out
    assert out.exists()
    assert out.read_bytes()[:4] == b"GGUF"
    manifest_path = out.with_suffix(".gguf.manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "gguf"
    assert manifest["quantization"] == "q4_k_m"
    assert "ollama" in manifest["ready_for"]


def test_exporter_missing_adapter_raises(tmp_path: Path):
    out = tmp_path / "model.gguf"
    cfg = ExportConfig(adapter_path=tmp_path / "nope", output_path=out)
    ex = Exporter(cfg)
    try:
        ex.export()
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")


def test_exporter_writes_ollama_modelfile(tmp_path: Path):
    adapter = tmp_path / "a"
    adapter.mkdir()
    (adapter / "training_metadata.json").write_text("{}")
    out = tmp_path / "model.gguf"
    cfg = ExportConfig(adapter_path=adapter, output_path=out)
    ex = Exporter(cfg)
    mf = ex.write_ollama_modelfile("my-llm")
    assert mf.exists()
    body = mf.read_text(encoding="utf-8")
    assert "FROM model.gguf" in body
    assert "PARAMETER" in body
    assert "SYSTEM" in body
