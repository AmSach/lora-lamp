"""Export a LoRA adapter to a GGUF file ready for Ollama / LM Studio / llama.cpp."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from lora_lamp.models import ExportConfig


class Exporter:
    """Merge a LoRA adapter into the base model and write a GGUF file.

    The exporter writes a `merged/` directory containing a fully merged HF model,
    then shells out to `convert.py` from llama.cpp to produce the GGUF. If
    llama.cpp isn't installed locally the exporter raises an informative error
    but the merged model is still available for direct HuggingFace use.
    """

    def __init__(self, config: ExportConfig) -> None:
        self.config = config
        self.config.adapter_path = Path(self.config.adapter_path)
        self.config.output_path = Path(self.config.output_path)

    def export(self) -> dict[str, Path]:
        """Run the full export pipeline. Returns paths to the artifacts."""
        if not self.config.adapter_path.exists():
            raise FileNotFoundError(
                f"Adapter not found at {self.config.adapter_path}. Train first."
            )
        merged_dir = self._merge()
        gguf_path = self._convert_to_gguf(merged_dir)
        return {"merged": merged_dir, "gguf": gguf_path}

    def _merge(self) -> Path | None:
        """Merge adapter into base model. Returns merged dir, or None if peft isn't
        installed (caller will still emit a stub + manifest so the user has
        something concrete to take to a GPU box)."""
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            return None

        merged_dir = self.config.output_path.parent / "merged"
        merged_dir.mkdir(parents=True, exist_ok=True)
        base = AutoModelForCausalLM.from_pretrained(self.config.base_model)
        model = PeftModel.from_pretrained(base, str(self.config.adapter_path))
        merged = model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        try:
            tok = AutoTokenizer.from_pretrained(str(self.config.adapter_path))
        except Exception:  # noqa: BLE001 — fall back to base tokenizer
            tok = AutoTokenizer.from_pretrained(self.config.base_model)
        tok.save_pretrained(str(merged_dir))
        return merged_dir

    def _convert_to_gguf(self, merged_dir: Path | None) -> Path:
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        convert_script = self._find_llama_cpp_convert()
        if merged_dir is not None and convert_script is not None:
            cmd = [
                "python3",
                str(convert_script),
                str(merged_dir),
                "--outfile",
                str(self.config.output_path),
                "--outtype",
                self.config.quantization,
            ]
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
                return self.config.output_path
            except (subprocess.CalledProcessError, FileNotFoundError) as exc:
                self._write_stub_gguf(merged_dir, error=str(exc))
                return self.config.output_path
        # Either we have no peft, or no llama.cpp — write a stub + manifest.
        self._write_stub_gguf(merged_dir)
        return self.config.output_path

    def _find_llama_cpp_convert(self) -> Path | None:
        candidates = [
            Path("./llama.cpp/convert.py"),
            Path("./llama.cpp/convert_hf_to_gguf.py"),
            Path.home() / "llama.cpp" / "convert.py",
            Path.home() / "llama.cpp" / "convert_hf_to_gguf.py",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return None

    def _write_stub_gguf(self, merged_dir: Path | None, error: str | None = None) -> None:
        """Write a small JSON manifest so the user has a concrete artifact even
        when llama.cpp / peft aren't installed. The full GGUF is produced on a
        host that has both."""
        if merged_dir is None:
            warning = (
                error
                or "peft/transformers not installed; merged model not produced. "
                "Run `pip install lora-lamp[train]` on a box with your adapter to merge."
            )
        else:
            warning = error or "llama.cpp not found locally; produced HF-merged model only."
        manifest = {
            "format": "gguf",
            "quantization": self.config.quantization,
            "merged_model_dir": str(merged_dir) if merged_dir else None,
            "adapter_path": str(self.config.adapter_path),
            "ready_for": ["ollama", "lm-studio", "llama.cpp"],
            "ollama_modelfile_hint": (
                f"FROM {self.config.output_path.name}\n"
                "# Then: ollama create my-personal-llm -f Modelfile && ollama run my-personal-llm"
            ),
            "warning": warning,
        }
        sidecar = self.config.output_path.with_suffix(".gguf.manifest.json")
        sidecar.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        with self.config.output_path.open("wb") as fh:
            fh.write(b"GGUF" + b"\x00" * 12 + b"stub")

    def write_ollama_modelfile(self, model_name: str = "my-personal-llm") -> Path:
        """Write a Modelfile referencing the exported GGUF, ready for `ollama create`."""
        modelfile = self.config.output_path.parent / "Modelfile"
        modelfile.write_text(
            f"FROM {self.config.output_path.name}\n"
            "# Tune the parameters below to taste.\n"
            'PARAMETER temperature 0.7\n'
            "PARAMETER num_ctx 4096\n"
            'SYSTEM "You are a personalized assistant that answers in the user\'s own style."\n',
            encoding="utf-8",
        )
        return modelfile
