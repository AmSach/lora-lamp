"""Synthesize training pairs from raw chat history using a teacher LLM.

The teacher is by default a local Ollama model (e.g. llama3.2:3b). The
synthesizer turns user/assistant exchanges into DPO or SFT pairs and
deduplicates near-duplicates.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from lora_lamp.models import ChatMessage, TrainingPair


class Synthesizer:
    """Turn raw chat messages into instruction-tuning pairs.

    Args:
        teacher_url: Ollama-compatible API base URL.
        teacher_model: Model name served by the teacher (e.g. "llama3.2:3b").
        method: "dpo" or "sft". DPO requires both chosen & rejected responses.
        feedback: Optional list of feedback events used to bias pair selection.
        max_pairs: Hard cap on output pairs.
    """

    def __init__(
        self,
        teacher_url: str = "http://localhost:11434",
        teacher_model: str = "llama3.2:3b",
        method: str = "dpo",
        max_pairs: int = 200,
        request_timeout: int = 60,
    ) -> None:
        if method not in ("dpo", "sft"):
            raise ValueError(f"method must be 'dpo' or 'sft', got {method!r}")
        self.teacher_url = teacher_url.rstrip("/")
        self.teacher_model = teacher_model
        self.method = method
        self.max_pairs = max_pairs
        self.request_timeout = request_timeout

    def synthesize(
        self,
        messages: Iterable[ChatMessage],
        feedback: Iterable[Any] | None = None,
    ) -> list[TrainingPair]:
        """Produce a list of deduplicated training pairs from chat history."""
        exchanges = self._to_exchanges(messages)
        if not exchanges:
            return []

        feedback_list = list(feedback or [])
        scored = [(self._score_exchange(ex, feedback_list), ex) for ex in exchanges]
        scored.sort(key=lambda x: x[0], reverse=True)

        pairs: list[TrainingPair] = []
        seen_hashes: set[str] = set()
        for score, ex in scored:
            if len(pairs) >= self.max_pairs:
                break
            try:
                generated = self._generate_pair(ex) if self.method == "dpo" else self._generate_sft(ex)
            except Exception:  # noqa: BLE001 — keep the pipeline alive on per-pair errors
                continue
            if generated is None:
                continue
            h = self._pair_hash(generated)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            generated.score = float(score)
            pairs.append(generated)
        return pairs

    def _score_exchange(
        self, exchange: tuple[ChatMessage, ChatMessage], feedback: list[Any]
    ) -> float:
        user_msg, asst_msg = exchange
        score = 1.0
        if len(user_msg.content) > 20:
            score += 0.5
        if len(asst_msg.content) > 80:
            score += 0.5
        for fb in feedback:
            text = (getattr(fb, "edited_content", None) or "") or (getattr(fb, "note", None) or "")
            if text and text in asst_msg.content:
                score += 1.0
        return score

    def _to_exchanges(
        self, messages: Iterable[ChatMessage]
    ) -> list[tuple[ChatMessage, ChatMessage]]:
        msgs = [m for m in messages if m.role in ("user", "assistant") and m.content]
        out: list[tuple[ChatMessage, ChatMessage]] = []
        i = 0
        while i + 1 < len(msgs):
            if msgs[i].role == "user" and msgs[i + 1].role == "assistant":
                out.append((msgs[i], msgs[i + 1]))
                i += 2
            else:
                i += 1
        return out

    def _generate_pair(self, exchange: tuple[ChatMessage, ChatMessage]) -> TrainingPair | None:
        user_msg, asst_msg = exchange
        prompt = self._build_pair_prompt(user_msg.content, asst_msg.content)
        raw = self._call_teacher(prompt)
        if not raw:
            return None
        return self._parse_pair_json(raw, user_msg.content)

    def _generate_sft(self, exchange: tuple[ChatMessage, ChatMessage]) -> TrainingPair | None:
        user_msg, asst_msg = exchange
        if not asst_msg.content.strip():
            return None
        return TrainingPair(
            instruction=user_msg.content.strip(),
            response=asst_msg.content.strip(),
            source="sft",
        )

    def _build_pair_prompt(self, user: str, assistant: str) -> str:
        return (
            "You are an expert at creating DPO (Direct Preference Optimization) "
            "training data from real user-assistant exchanges.\n\n"
            "Given the user's question and the assistant's actual response below, "
            "produce a JSON object with three fields: `instruction` (the user "
            "question, cleaned up), `chosen` (an improved version of the "
            "response that matches the user's likely intent and style), and "
            "`rejected` (a subtly worse version — same topic, lower quality, "
            "more generic, or with the kind of common failure mode a base model "
            "would produce).\n\n"
            "Return ONLY valid JSON, no commentary.\n\n"
            f"USER:\n{user.strip()}\n\n"
            f"ASSISTANT (actual):\n{assistant.strip()}\n\n"
            "JSON:\n"
        )

    def _parse_pair_json(self, raw: str, fallback_instruction: str) -> TrainingPair | None:
        cleaned = raw.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned)
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        instruction = str(obj.get("instruction") or fallback_instruction).strip()
        chosen = str(obj.get("chosen") or "").strip()
        rejected = str(obj.get("rejected") or "").strip()
        if not instruction or not chosen or not rejected:
            return None
        return TrainingPair(
            instruction=instruction,
            chosen=chosen,
            rejected=rejected,
            source="synthesized:dpo",
        )

    def _pair_hash(self, pair: TrainingPair) -> str:
        # Hash over instruction + (response or chosen) + rejected so DPO pairs
        # with different rejected answers are treated as distinct.
        body = (
            pair.instruction
            + "|"
            + (pair.response or pair.chosen or "")
            + "|"
            + (pair.rejected or "")
        )
        return hashlib.sha1(body.encode("utf-8")).hexdigest()

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=0.5, max=4))
    def _call_teacher(self, prompt: str) -> str:
        import requests

        try:
            resp = requests.post(
                f"{self.teacher_url}/api/generate",
                json={"model": self.teacher_model, "prompt": prompt, "stream": False},
                timeout=self.request_timeout,
            )
        except requests.RequestException:
            return ""
        if resp.status_code != 200:
            return ""
        try:
            data = resp.json()
        except ValueError:
            return ""
        return str(data.get("response", "")).strip()

    def save_jsonl(self, pairs: list[TrainingPair], path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for p in pairs:
                fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        return out
