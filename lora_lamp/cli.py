"""LoRALamp CLI — `lora-lamp personalize` does the whole pipeline in one command."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn

from lora_lamp import __version__
from lora_lamp.export import Exporter, ExportConfig
from lora_lamp.ingest import Ingestor
from lora_lamp.synthesize import Synthesizer
from lora_lamp.train import TrainConfig, Trainer


console = Console()
ERR = Console(stderr=True)


def _err(msg: str) -> None:
    ERR.print(f"[red]error:[/red] {msg}")


@click.group()
@click.version_option(__version__, prog_name="lora-lamp")
def main() -> None:
    """LoRALamp — one-click personal fine-tuning for local LLMs."""


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output", "-o", type=click.Path(path_type=Path), default=Path("./output"), help="Output dir"
)
@click.option("--method", type=click.Choice(["sft", "dpo"]), default="dpo", help="Training method")
@click.option("--base-model", default="meta-llama/Llama-3.2-3B", help="Base model name or path")
@click.option("--teacher", default="llama3.2:3b", help="Teacher model served by Ollama")
@click.option("--teacher-url", default="http://localhost:11434", help="Ollama API base URL")
@click.option("--max-pairs", default=200, type=int, help="Maximum training pairs to synthesize")
@click.option(
    "--quantization",
    default="q4_k_m",
    type=click.Choice(["q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q8_0", "f16", "f32"]),
    help="GGUF quantization",
)
@click.option("--no-train", is_flag=True, help="Stop after synthesizing pairs (no training/export)")
def personalize(
    source: Path,
    output: Path,
    method: str,
    base_model: str,
    teacher: str,
    teacher_url: str,
    max_pairs: int,
    quantization: str,
    no_train: bool,
) -> None:
    """Personalize a local LLM from chat history in SOURCE."""
    output.mkdir(parents=True, exist_ok=True)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Ingesting chat history…", total=None)
        try:
            ingestor = Ingestor(source)
            messages = ingestor.messages()
            feedback = ingestor.feedback()
        except Exception as exc:  # noqa: BLE001
            _err(f"Failed to ingest {source}: {exc}")
            sys.exit(2)
        progress.update(task, completed=True)
        console.print(
            Panel(
                f"Loaded [bold]{len(messages)}[/bold] messages, "
                f"[bold]{len(feedback)}[/bold] feedback events from {source.name}",
                title="Ingest",
                border_style="green",
            )
        )

        if not messages:
            _err("No messages found in source. Check the file format.")
            sys.exit(2)

        task = progress.add_task(f"Synthesizing pairs with {teacher}…", total=None)
        try:
            synth = Synthesizer(
                teacher_url=teacher_url,
                teacher_model=teacher,
                method=method,
                max_pairs=max_pairs,
            )
            pairs = synth.synthesize(messages, feedback)
        except Exception as exc:  # noqa: BLE001
            _err(f"Synthesis failed: {exc}")
            sys.exit(3)
        progress.update(task, completed=True)

    if not pairs:
        _err(
            f"Synthesizer produced 0 pairs. Is Ollama running on {teacher_url} "
            f"with model '{teacher}' pulled?"
        )
        sys.exit(3)

    pairs_path = synth.save_jsonl(pairs, output / "pairs.jsonl")
    console.print(
        Panel(
            f"[bold]{len(pairs)}[/bold] {method.upper()} pairs written to {pairs_path}",
            title="Synthesize",
            border_style="green",
        )
    )

    if no_train:
        console.print(f"[yellow]--no-train set; stopping. Pairs saved at {pairs_path}[/yellow]")
        return

    console.print(
        f"\n[bold]Next:[/bold] train a LoRA on these pairs and export to GGUF.\n"
        f"  cd {output.parent} && lora-lamp train pairs.jsonl --base-model {base_model}\n"
        f"  lora-lamp export {output / 'adapter'} --output {output / 'model.gguf'}\n"
    )


@main.command()
@click.argument("pairs_file", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output", "-o", type=click.Path(path_type=Path), default=Path("./output"), help="Output dir"
)
@click.option("--method", type=click.Choice(["sft", "dpo"]), default="dpo", help="Training method")
@click.option("--base-model", default="meta-llama/Llama-3.2-3B", help="Base model")
@click.option("--lora-r", default=16, type=int, help="LoRA rank")
@click.option("--lora-alpha", default=32, type=int, help="LoRA alpha")
@click.option("--epochs", default=3, type=int, help="Number of epochs")
@click.option("--lr", default=2e-4, type=float, help="Learning rate")
def train(
    pairs_file: Path,
    output: Path,
    method: str,
    base_model: str,
    lora_r: int,
    lora_alpha: int,
    epochs: int,
    lr: float,
) -> None:
    """Train a LoRA on a JSONL of pairs produced by `personalize`."""
    from lora_lamp.models import TrainingPair

    pairs: list[TrainingPair] = []
    with pairs_file.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                _err(f"Bad JSON at line {lineno}: {exc}")
                sys.exit(2)
            try:
                pairs.append(TrainingPair(**obj))
            except Exception as exc:  # noqa: BLE001
                _err(f"Bad pair at line {lineno}: {exc}")
                sys.exit(2)

    if not pairs:
        _err("No valid pairs in input")
        sys.exit(2)

    config = TrainConfig(
        base_model=base_model,
        output_dir=output,
        method=method,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        num_epochs=epochs,
        learning_rate=lr,
    )

    try:
        trainer = Trainer(pairs, config)
        adapter_dir = trainer.train()
    except RuntimeError as exc:
        _err(str(exc))
        sys.exit(4)
    except Exception as exc:  # noqa: BLE001
        _err(f"Training failed: {exc}")
        sys.exit(4)

    console.print(
        Panel(
            f"LoRA adapter saved to [bold]{adapter_dir}[/bold]",
            title="Train",
            border_style="green",
        )
    )


@main.command()
@click.argument("adapter", type=click.Path(exists=True, path_type=Path))
@click.option("--output", "-o", type=click.Path(path_type=Path), required=True, help="GGUF output path")
@click.option("--base-model", default="meta-llama/Llama-3.2-3B", help="Base model used during training")
@click.option(
    "--quantization",
    default="q4_k_m",
    type=click.Choice(["q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q8_0", "f16", "f32"]),
    help="GGUF quantization",
)
def export(adapter: Path, output: Path, base_model: str, quantization: str) -> None:
    """Merge a LoRA adapter and export to GGUF for Ollama/LM Studio/llama.cpp."""
    cfg = ExportConfig(
        adapter_path=adapter,
        output_path=output,
        base_model=base_model,
        quantization=quantization,
    )
    try:
        exporter = Exporter(cfg)
        artifacts = exporter.export()
    except Exception as exc:  # noqa: BLE001
        _err(f"Export failed: {exc}")
        sys.exit(5)

    modelfile = exporter.write_ollama_modelfile()
    console.print(
        Panel(
            f"Merged model: {artifacts['merged']}\n"
            f"GGUF: {artifacts['gguf']}\n"
            f"Modelfile: {modelfile}\n\n"
            f"Try it:\n"
            f"  ollama create my-llm -f {modelfile}\n"
            f"  ollama run my-llm",
            title="Export",
            border_style="green",
        )
    )


@main.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
def inspect(source: Path) -> None:
    """Show detected format, message count, and a few sample messages."""
    try:
        ingestor = Ingestor(source)
    except Exception as exc:  # noqa: BLE001
        _err(str(exc))
        sys.exit(2)

    msgs = ingestor.messages()
    detected = getattr(ingestor, "_format", "unknown")
    click.echo(json.dumps({
        "format": detected,
        "message_count": len(msgs),
        "sample": [
            {"role": m.role, "content": m.content[:120]}
            for m in msgs[:5]
        ],
    }, indent=2))


@main.command()
@click.option("--host", default="127.0.0.1", help="Bind host")
@click.option("--port", default=8765, type=int, help="Bind port")
def serve(host: str, port: int) -> None:
    """Start the FastAPI dashboard."""
    try:
        import uvicorn
    except ImportError:
        _err("Server requires fastapi + uvicorn. Install with `pip install lora-lamp[server]`.")
        sys.exit(2)
    uvicorn.run("lora_lamp.server:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
