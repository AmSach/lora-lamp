"""QLoRA / LoRA training loop, wrapping peft + trl with sensible defaults.

This module exposes a high-level `Trainer` class. Real training requires
`torch` + `peft` + `trl`; if they aren't available the trainer raises an
informative error so the rest of the pipeline (ingest, synthesize, export)
remains usable on machines without a GPU.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from lora_lamp.models import TrainConfig, TrainingPair


class Trainer:
    """Train a LoRA adapter on a base model from a list of TrainingPair.

    Args:
        pairs: Output of `Synthesizer.synthesize()` or a loaded JSONL file.
        config: TrainConfig with method/base_model/hyperparameters.
    """

    def __init__(self, pairs: list[TrainingPair], config: TrainConfig) -> None:
        if not pairs:
            raise ValueError("Cannot train on an empty pair list")
        self.pairs = pairs
        self.config = config
        self._check_deps()

    def _check_deps(self) -> None:
        missing: list[str] = []
        try:
            import peft  # noqa: F401
        except ImportError:
            missing.append("peft")
        try:
            import trl  # noqa: F401
        except ImportError:
            missing.append("trl")
        try:
            import transformers  # noqa: F401
        except ImportError:
            missing.append("transformers")
        if missing:
            raise RuntimeError(
                "Training dependencies not installed: "
                + ", ".join(missing)
                + ". Install with `pip install lora-lamp[train]`."
            )

    def prepare_dataset(self) -> Any:
        """Convert TrainingPair list into a HuggingFace Dataset."""
        from datasets import Dataset

        if self.config.method == "dpo":
            rows = [
                {
                    "prompt": p.instruction,
                    "chosen": p.chosen or "",
                    "rejected": p.rejected or "",
                }
                for p in self.pairs
                if p.is_dpo()
            ]
        else:
            rows = [{"prompt": p.instruction, "response": p.response or ""} for p in self.pairs]
        if not rows:
            raise ValueError(
                f"No usable rows for method={self.config.method!r}. "
                "Did the synthesizer produce DPO pairs?"
            )
        return Dataset.from_list(rows)

    def train(self) -> Path:
        """Run the training loop and return the path to the saved adapter."""
        random.seed(self.config.seed)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        dataset = self.prepare_dataset()
        model, tokenizer = self._load_model_and_tokenizer()
        model = self._apply_lora(model)
        trainer = self._build_trainer(model, tokenizer, dataset)
        trainer.train()
        adapter_dir = self.config.output_dir / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))
        self._write_training_metadata(adapter_dir, len(dataset))
        return adapter_dir

    def _load_model_and_tokenizer(self) -> tuple[Any, Any]:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        quant_config = None
        if self._has_cuda():
            from transformers import BitsAndBytesConfig

            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_kwargs: dict[str, Any] = {"device_map": "auto"}
        if quant_config is not None:
            model_kwargs["quantization_config"] = quant_config
        model = AutoModelForCausalLM.from_pretrained(self.config.base_model, **model_kwargs)
        return model, tokenizer

    def _has_cuda(self) -> bool:
        try:
            import torch

            return bool(torch.cuda.is_available())
        except ImportError:
            return False

    def _apply_lora(self, model: Any) -> Any:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        if self._has_cuda():
            model = prepare_model_for_kbit_training(model)
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=self.config.target_modules,
        )
        return get_peft_model(model, lora_config)

    def _build_trainer(self, model: Any, tokenizer: Any, dataset: Any) -> Any:
        if self.config.method == "dpo":
            from trl import DPOTrainer

            return DPOTrainer(
                model=model,
                ref_model=None,
                args=self._training_args(),
                train_dataset=dataset,
                tokenizer=tokenizer,
                max_length=self.config.max_seq_length,
            )
        from trl import SFTTrainer, SFTConfig

        sft_config = SFTConfig(
            output_dir=str(self.config.output_dir),
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.grad_accum,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            max_seq_length=self.config.max_seq_length,
            seed=self.config.seed,
            logging_steps=5,
            save_strategy="no",
        )
        return SFTTrainer(
            model=model,
            args=sft_config,
            train_dataset=dataset,
            processing_class=tokenizer,
        )

    def _training_args(self) -> Any:
        from trl import DPOConfig

        return DPOConfig(
            output_dir=str(self.config.output_dir),
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.grad_accum,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            max_length=self.config.max_seq_length,
            seed=self.config.seed,
            logging_steps=5,
            save_strategy="no",
        )

    def _write_training_metadata(self, adapter_dir: Path, dataset_size: int) -> None:
        meta = {
            "base_model": self.config.base_model,
            "method": self.config.method,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "lora_dropout": self.config.lora_dropout,
            "num_epochs": self.config.num_epochs,
            "dataset_size": dataset_size,
        }
        (adapter_dir / "training_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
