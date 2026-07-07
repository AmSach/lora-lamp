"""Data models for LoRALamp."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class FeedbackVerdict(str, Enum):
    """User feedback on a chat message."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    EDITED = "edited"
    SAVED = "saved"
    NEUTRAL = "neutral"


class ChatMessage(BaseModel):
    """A single chat message from a conversation history export."""

    role: str
    content: str
    timestamp: datetime | None = None
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("role")
    @classmethod
    def _normalise_role(cls, v: str) -> str:
        v = v.strip().lower()
        if v in ("user", "human"):
            return "user"
        if v in ("assistant", "ai", "bot", "model", "gpt", "claude"):
            return "assistant"
        if v in ("system",):
            return "system"
        return v


class FeedbackEvent(BaseModel):
    """A user feedback signal (thumbs up/down, edit, save)."""

    message_id: str | None = None
    verdict: FeedbackVerdict
    edited_content: str | None = None
    note: str | None = None
    timestamp: datetime | None = None


class TrainingPair(BaseModel):
    """A single SFT or DPO training example."""

    instruction: str
    response: str | None = None
    chosen: str | None = None
    rejected: str | None = None
    source: str = "synthesized"
    score: float = 1.0

    def is_dpo(self) -> bool:
        return self.chosen is not None and self.rejected is not None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class TrainConfig(BaseModel):
    """Configuration for the LoRA training run."""

    base_model: str = "meta-llama/Llama-3.2-3B"
    output_dir: Path = Path("./output")
    method: str = "dpo"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 1
    grad_accum: int = 8
    max_seq_length: int = 1024
    warmup_steps: int = 10
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    seed: int = 42

    @field_validator("method")
    @classmethod
    def _validate_method(cls, v: str) -> str:
        v = v.lower().strip()
        if v not in ("sft", "dpo"):
            raise ValueError(f"method must be 'sft' or 'dpo', got {v!r}")
        return v


class ExportConfig(BaseModel):
    """Configuration for exporting the LoRA adapter to GGUF."""

    adapter_path: Path
    output_path: Path
    base_model: str = "meta-llama/Llama-3.2-3B"
    quantization: str = "q4_k_m"

    @field_validator("quantization")
    @classmethod
    def _validate_quantization(cls, v: str) -> str:
        v = v.lower().strip()
        valid = ("q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q8_0", "f16", "f32")
        if v not in valid:
            raise ValueError(f"quantization must be one of {valid}, got {v!r}")
        return v
