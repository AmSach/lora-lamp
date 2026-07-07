# 🔧 LoRALamp

> One-click personal fine-tuning for local LLMs. Turn your chat history into a LoRA adapter that runs on your laptop — no PyTorch setup, no GPU required.

Point LoRALamp at your Ollama model, give it your chat history and 👍/👎 feedback, and it spits out a personalized LoRA adapter ready to drop into Ollama, LM Studio, or llama.cpp.

## Why?

Local LLMs (Llama, Qwen, Phi) ship generic. The moment you start using one for *your* work — your code style, your client's domain, your preferences — you hit a wall. Memory tools inject context but never change the model. Full fine-tuning needs a 24GB GPU and a 200-line config.

**LoRALamp bridges both worlds.** One command, runs on a MacBook, ships you a `.safetensors` you can hot-swap into Ollama.

## Quick start

```bash
# 1. Install
pip install lora-lamp

# 2. Synthesize training pairs from your chat history (needs Ollama running)
lora-lamp personalize ~/Downloads/chatgpt-export/conversations.json

# 3. Train a LoRA (needs GPU for real training; pairs.jsonl works on any box)
lora-lamp train output/pairs.jsonl --base-model meta-llama/Llama-3.2-3B

# 4. Merge + export to GGUF (needs llama.cpp for full GGUF, otherwise HF-merged)
lora-lamp export output/adapter --output output/my-llm.gguf

# 5. Drop into Ollama
ollama create my-llm -f output/Modelfile
ollama run my-llm
```

That's it. One .gguf file, fully yours, never left your laptop.

## What it does

**`lora-lamp personalize <chat-history.json>`** runs the full pipeline:

1. **Ingest** — parses ChatGPT, Claude, OpenAI, JSONL, CSV, or raw text logs
2. **Synthesize** — uses a local teacher (Ollama, default `llama3.2:3b`) to turn 50 chat exchanges into 30 DPO pairs (`{instruction, chosen, rejected}`) or SFT pairs (`{prompt, response}`). Deduplicates near-duplicates.
3. **Train** — QLoRA on Llama-3.2-3B / Qwen2.5-3B / Phi-3.5-mini base, 3 epochs, r=16, α=32. Target: <30 min on M2 MacBook Air, <10 min on M3 Pro.
4. **Export** — merges the adapter and writes a `q4_k_m` GGUF (or the requested quant) + an Ollama `Modelfile`.

## Supported chat history formats

- **ChatGPT export** — `conversations.json` from Settings → Data Controls → Export
- **Claude export** — `claude-*.json` from claude.ai account settings
- **OpenAI API logs** — any JSON dump of `{"role": ..., "content": ...}` messages
- **Generic JSONL** — one `{role, content}` per line
- **CSV** — `role,content` columns
- **Raw text** — `User: ...\nAssistant: ...` transcripts

## CLI

```
lora-lamp personalize SOURCE [OPTIONS]
lora-lamp inspect SOURCE
lora-lamp train PAIRS_FILE [OPTIONS]
lora-lamp export ADAPTER --output GGUF_PATH [OPTIONS]
lora-lamp serve [--host HOST] [--port PORT]
```

### Common flags

| Flag | What it does |
|------|--------------|
| `--method` | `dpo` (preference pairs) or `sft` (single response) |
| `--base-model` | HF model id, default `meta-llama/Llama-3.2-3B` |
| `--teacher` | Ollama model used for synthesis, default `llama3.2:3b` |
| `--max-pairs` | Cap on training pairs, default 200 |
| `--quantization` | GGUF quant: `q4_k_m`, `q5_k_m`, `q8_0`, `f16`, `f32` |
| `--no-train` | Stop after synthesizing pairs (great for inspecting data) |
| `--lora-r` / `--lora-alpha` | LoRA rank / alpha (default 16 / 32) |
| `--epochs` / `--lr` | Training hyperparameters |

## Optional installs

```bash
pip install lora-lamp[train]   # peft, trl, transformers, datasets, accelerate, bitsandbytes/mlx-lm
pip install lora-lamp[server]  # fastapi + uvicorn for the dashboard
pip install lora-lamp[export]  # gguf helpers
pip install lora-lamp[dev]     # pytest, ruff
```

## Dashboard

```bash
lora-lamp serve --port 8765
# → http://127.0.0.1:8765
```

Upload a chat export, pick a base model, hit "Personalize", download `pairs.jsonl`.

## Architecture

```
lora_lamp/
├── __init__.py
├── cli.py            # Click CLI (personalize / train / export / inspect / serve)
├── models.py         # Pydantic models: ChatMessage, FeedbackEvent, TrainingPair, configs
├── ingest.py         # Parsers for ChatGPT / Claude / JSONL / CSV / raw text
├── synthesize.py     # Chat history → DPO/SFT pairs via teacher LLM, dedup
├── train.py          # QLoRA wrapper around peft + trl
├── export.py         # Adapter merge → GGUF (via llama.cpp convert.py) + Modelfile
└── server.py         # FastAPI dashboard
```

## Why this wins now

- **SLMs hit the sweet spot in 2025** — Llama-3.2-3B, Qwen2.5-3B, Phi-3.5-mini all run comfortably on consumer hardware and respond well to small LoRAs.
- **Quantization matured** — `q4_k_m` gives near-fp16 quality at 1/4 the size.
- **Memory tools stopped at the model boundary** — the obvious next step (actually fine-tune) is wide open.
- **Privacy zeitgeist** — every week another "your data was used to train X" story. Local-only fine-tuning is the answer.
- **First-mover UX advantage** — every other tool assumes you already know what LoRA, QLoRA, and DPO mean. LoRALamp assumes you don't, and shouldn't have to.

## Development

```bash
git clone https://github.com/AmSach/lora-lamp
cd lora-lamp
pip install -e ".[dev,train,server]"
pytest tests/ -v
```

## License

MIT — see `LICENSE`.

## Acknowledgments

Built on the shoulders of:
- [🤗 PEFT](https://github.com/huggingface/peft) for LoRA / QLoRA
- [🤗 TRL](https://github.com/huggingface/trl) for DPO + SFT trainers
- [Ollama](https://ollama.com) for the local teacher runtime
- [llama.cpp](https://github.com/ggerganov/llama.cpp) for GGUF conversion
