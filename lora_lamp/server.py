"""Minimal FastAPI dashboard for LoRALamp.

Exposes a single page where the user can upload chat history, watch
synthesis + training progress, and download the resulting GGUF.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from lora_lamp.export import Exporter, ExportConfig
from lora_lamp.ingest import Ingestor
from lora_lamp.synthesize import Synthesizer
from lora_lamp.train import TrainConfig, Trainer


app = FastAPI(title="LoRALamp", version="0.1.0")

INDEX_HTML = """<!doctype html>
<html lang=\"en\">
<head>
<meta charset=\"utf-8\" />
<title>LoRALamp</title>
<style>
  :root { color-scheme: dark; }
  body {
    font-family: -apple-system, system-ui, sans-serif;
    background: #0d0d0e;
    color: #f5f1e8;
    margin: 0;
    padding: 2rem;
    max-width: 720px;
    margin-inline: auto;
  }
  h1 { font-weight: 600; letter-spacing: -0.02em; }
  .card {
    background: #1a1917;
    border: 1px solid #2a2725;
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
  }
  label { display: block; font-size: 0.85rem; opacity: 0.8; margin-bottom: 0.4rem; }
  input[type=file], select, input[type=text] {
    width: 100%;
    background: #0d0d0e;
    color: inherit;
    border: 1px solid #2a2725;
    border-radius: 6px;
    padding: 0.5rem;
    margin-bottom: 0.75rem;
    box-sizing: border-box;
  }
  button {
    background: #d8a657;
    color: #1a1917;
    border: none;
    border-radius: 6px;
    padding: 0.6rem 1rem;
    font-weight: 600;
    cursor: pointer;
  }
  button:hover { background: #e6b66b; }
  pre {
    background: #0a0a0b;
    border: 1px solid #2a2725;
    border-radius: 6px;
    padding: 0.75rem;
    overflow-x: auto;
    font-size: 0.8rem;
  }
  .row { display: flex; gap: 0.5rem; }
  .row > * { flex: 1; }
  small { color: #888; }
</style>
</head>
<body>
<h1>🔧 LoRALamp</h1>
<p>One-click personal fine-tuning. Upload chat history, get a LoRA adapter back.</p>

<div class=\"card\">
  <label>Chat history (JSON, JSONL, or CSV)</label>
  <input type=\"file\" id=\"file\" accept=\".json,.jsonl,.csv\" />
  <label>Base model</label>
  <input type=\"text\" id=\"model\" value=\"meta-llama/Llama-3.2-3B\" />
  <label>Method</label>
  <select id=\"method\">
    <option value=\"dpo\">DPO (preference pairs)</option>
    <option value=\"sft\">SFT (single response)</option>
  </select>
  <label>Teacher model (Ollama)</label>
  <input type=\"text\" id=\"teacher\" value=\"llama3.2:3b\" />
  <button onclick=\"submitJob()\">Personalize</button>
</div>

<div class=\"card\" id=\"status\" style=\"display:none\">
  <h3 id=\"statusTitle\">Working…</h3>
  <pre id=\"statusBody\"></pre>
  <div id=\"downloadArea\"></div>
</div>

<script>
async function submitJob() {
  const file = document.getElementById('file').files[0];
  if (!file) { alert('Pick a chat history file first'); return; }
  const form = new FormData();
  form.append('file', file);
  form.append('model', document.getElementById('model').value);
  form.append('method', document.getElementById('method').value);
  form.append('teacher', document.getElementById('teacher').value);
  const status = document.getElementById('status');
  const title = document.getElementById('statusTitle');
  const body = document.getElementById('statusBody');
  status.style.display = 'block';
  title.textContent = 'Uploading + synthesizing…';
  body.textContent = '';
  const res = await fetch('/personalize', { method: 'POST', body: form });
  const data = await res.json();
  if (!res.ok) { title.textContent = 'Error'; body.textContent = JSON.stringify(data, null, 2); return; }
  title.textContent = 'Done — ' + data.pairs + ' pairs synthesized';
  body.textContent = JSON.stringify(data, null, 2);
  const dl = document.getElementById('downloadArea');
  dl.innerHTML = '<a href=\"/download/' + data.job_id + '/pairs.jsonl\"><button>Download pairs.jsonl</button></a>';
}
</script>
</body>
</html>
"""


class PersonalizeResponse(BaseModel):
    job_id: str
    pairs: int
    artifacts: list[str]


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/personalize", response_model=PersonalizeResponse)
async def personalize(
    file: UploadFile = File(...),
    model: str = "meta-llama/Llama-3.2-3B",
    method: str = "dpo",
    teacher: str = "llama3.2:3b",
) -> PersonalizeResponse:
    workdir = Path(tempfile.mkdtemp(prefix="lora-lamp-"))
    src = workdir / (file.filename or "upload")
    with src.open("wb") as fh:
        shutil.copyfileobj(file.file, fh)

    try:
        ingestor = Ingestor(src)
        messages = ingestor.messages()
        feedback = ingestor.feedback()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Ingest failed: {exc}") from exc

    if not messages:
        raise HTTPException(status_code=400, detail="No messages found in upload")

    try:
        synth = Synthesizer(teacher_model=teacher, method=method, max_pairs=100)
        pairs = synth.synthesize(messages, feedback)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Synthesize failed: {exc}") from exc

    if not pairs:
        raise HTTPException(status_code=500, detail="Synthesizer produced 0 pairs")

    pairs_path = synth.save_jsonl(pairs, workdir / "pairs.jsonl")
    return PersonalizeResponse(
        job_id=workdir.name,
        pairs=len(pairs),
        artifacts=[str(pairs_path)],
    )


@app.get("/download/{job_id}/{name}")
def download(job_id: str, name: str) -> FileResponse:
    path = Path(tempfile.gettempdir()) / job_id / name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    return FileResponse(path)


@app.exception_handler(Exception)
async def _unhandled(_: Any, exc: Exception) -> JSONResponse:  # noqa: ARG001
    return JSONResponse(status_code=500, content={"error": str(exc)})
