"""Chat history ingestion — parse exports from various sources into a unified stream."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from lora_lamp.models import ChatMessage, FeedbackEvent, FeedbackVerdict


class Ingestor:
    """Parse chat history exports from various formats.

    Supported formats:
    - OpenAI export (conversations.json from ChatGPT data export)
    - Claude export (claude-*.json from claude.ai)
    - Generic JSONL (one message per line)
    - Generic JSON (list of {role, content} or {messages: [...]} dicts)
    - CSV with role,content columns
    - Raw text "User: ...\nAssistant: ..." logs
    """

    def __init__(self, source: str | Path) -> None:
        self.source = Path(source)
        if not self.source.exists():
            raise FileNotFoundError(f"Source not found: {self.source}")
        self._format = self._detect_format()

    def _detect_format(self) -> str:
        name = self.source.name.lower()
        if name.endswith(".jsonl") or name.endswith(".ndjson"):
            return "jsonl"
        if name.endswith(".csv"):
            return "csv"
        if name.endswith(".txt") or name.endswith(".log"):
            return "raw"
        if name.endswith(".json"):
            try:
                data = json.loads(self.source.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return "raw"
            if isinstance(data, list):
                if not data:
                    return "json"
                if isinstance(data[0], dict) and "mapping" in data[0]:
                    return "openai"
                if isinstance(data[0], dict) and "chat_messages" in data[0]:
                    return "claude"
                if isinstance(data[0], dict) and "role" in data[0]:
                    return "json"
            if isinstance(data, dict):
                if "messages" in data and isinstance(data["messages"], list):
                    return "json"
                if "mapping" in data:
                    return "openai"
            return "json"
        return "raw"

    def messages(self) -> list[ChatMessage]:
        """Return all chat messages from the source."""
        parsers: dict[str, Any] = {
            "openai": self._parse_openai,
            "claude": self._parse_claude,
            "jsonl": self._parse_jsonl,
            "json": self._parse_json,
            "csv": self._parse_csv,
            "raw": self._parse_raw,
        }
        parser = parsers.get(self._format)
        if parser is None:
            raise ValueError(f"Unknown format: {self._format}")
        return list(parser())

    def feedback(self) -> list[FeedbackEvent]:
        """Extract any explicit feedback signals embedded in the source.

        Most exports don't include feedback, so this is best-effort.
        """
        events: list[FeedbackEvent] = []
        if self._format == "openai":
            try:
                data = json.loads(self.source.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return events
            for conv in data if isinstance(data, list) else []:
                meta = conv.get("feedback", []) or []
                for fb in meta:
                    try:
                        events.append(
                            FeedbackEvent(
                                message_id=fb.get("message_id"),
                                verdict=FeedbackVerdict(
                                    "positive" if fb.get("rating") == "thumbs_up" else "negative"
                                ),
                                note=fb.get("text"),
                            )
                        )
                    except ValueError:
                        continue
        return events

    def _iter_openai(self, data: Any) -> Iterator[ChatMessage]:
        if not isinstance(data, list):
            return
        for conv in data:
            if not isinstance(conv, dict):
                continue
            mapping = conv.get("mapping", {})
            if not isinstance(mapping, dict):
                continue
            for node in mapping.values():
                if not isinstance(node, dict):
                    continue
                msg = node.get("message")
                if not isinstance(msg, dict):
                    continue
                author = msg.get("author", {}) or {}
                role = author.get("role", "user")
                parts = msg.get("content", {}).get("parts", []) or []
                content = "\n".join(str(p) for p in parts if p)
                if not content or role not in ("user", "assistant", "system"):
                    continue
                ts = msg.get("create_time")
                yield ChatMessage(
                    role=role,
                    content=content,
                    timestamp=ts,
                    metadata={"id": msg.get("id"), "conv_id": conv.get("id")},
                )

    def _parse_openai(self) -> Iterator[ChatMessage]:
        try:
            data = json.loads(self.source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse OpenAI export: {exc}") from exc
        yield from self._iter_openai(data)

    def _iter_claude(self, data: Any) -> Iterator[ChatMessage]:
        if not isinstance(data, list):
            return
        for conv in data:
            if not isinstance(conv, dict):
                continue
            for msg in conv.get("chat_messages", []) or []:
                if not isinstance(msg, dict):
                    continue
                role = msg.get("sender", "user")
                content = msg.get("text", "")
                if not content:
                    continue
                if role not in ("user", "assistant", "system", "human"):
                    continue
                yield ChatMessage(
                    role="user" if role in ("user", "human") else role,
                    content=content,
                    timestamp=msg.get("created_at"),
                    metadata={"id": msg.get("uuid")},
                )

    def _parse_claude(self) -> Iterator[ChatMessage]:
        try:
            data = json.loads(self.source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse Claude export: {exc}") from exc
        yield from self._iter_claude(data)

    def _parse_jsonl(self) -> Iterator[ChatMessage]:
        with self.source.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {lineno}: {exc}") from exc
                if not isinstance(obj, dict):
                    continue
                role = obj.get("role")
                content = obj.get("content")
                if not role or content is None:
                    continue
                yield ChatMessage(
                    role=str(role),
                    content=str(content),
                    timestamp=obj.get("timestamp"),
                    name=obj.get("name"),
                )

    def _parse_json(self) -> Iterator[ChatMessage]:
        try:
            data = json.loads(self.source.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Could not parse JSON: {exc}") from exc
        if isinstance(data, list):
            for obj in data:
                if isinstance(obj, dict) and "role" in obj and "content" in obj:
                    yield ChatMessage(
                        role=str(obj["role"]),
                        content=str(obj["content"]),
                        timestamp=obj.get("timestamp"),
                    )
            return
        if isinstance(data, dict):
            msgs = data.get("messages", [])
            if isinstance(msgs, list):
                for obj in msgs:
                    if isinstance(obj, dict) and "role" in obj and "content" in obj:
                        yield ChatMessage(
                            role=str(obj["role"]),
                            content=str(obj["content"]),
                            timestamp=obj.get("timestamp"),
                        )

    def _parse_csv(self) -> Iterator[ChatMessage]:
        import csv

        with self.source.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if "role" not in row or "content" not in row:
                    continue
                yield ChatMessage(
                    role=row["role"],
                    content=row["content"],
                    timestamp=row.get("timestamp"),
                )

    def _parse_raw(self) -> Iterator[ChatMessage]:
        """Parse 'User: ...\\nAssistant: ...' style logs."""
        text = self.source.read_text(encoding="utf-8", errors="replace")
        pattern = re.compile(r"^(User|Human|Assistant|AI|System|Claude|GPT):\s*(.*?)(?=^(?:User|Human|Assistant|AI|System|Claude|GPT):|\Z)", re.MULTILINE | re.DOTALL)
        for match in pattern.finditer(text):
            speaker = match.group(1).lower()
            content = match.group(2).strip()
            if not content:
                continue
            if speaker in ("user", "human"):
                role = "user"
            elif speaker in ("assistant", "ai", "claude", "gpt"):
                role = "assistant"
            else:
                role = "system"
            yield ChatMessage(role=role, content=content)

    def conversations(self) -> list[list[ChatMessage]]:
        """Group messages into conversations (split on assistant->user transitions)."""
        msgs = self.messages()
        convs: list[list[ChatMessage]] = []
        current: list[ChatMessage] = []
        for m in msgs:
            if m.role == "user" and current and current[-1].role == "assistant":
                if current:
                    convs.append(current)
                current = [m]
            else:
                current.append(m)
        if current:
            convs.append(current)
        return [c for c in convs if any(m.role == "user" and m.content for m in c)]
