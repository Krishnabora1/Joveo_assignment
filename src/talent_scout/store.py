"""Long-term memory using LangGraph InMemoryStore with optional JSON persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langgraph.store.memory import InMemoryStore

from talent_scout.config import get_settings


class PersistentMemoryStore:
    """Thin wrapper around LangGraph's InMemoryStore that persists user preferences to disk."""

    NAMESPACE_PREFIX = "users"

    def __init__(self, persist_path: str | None = None) -> None:
        cfg = get_settings()
        self.persist_path = Path(persist_path or cfg.store_persist_path)
        self.store = InMemoryStore()
        self._load_from_disk()

    def _load_from_disk(self) -> None:
        if not self.persist_path.exists():
            return
        try:
            data = json.loads(self.persist_path.read_text(encoding="utf-8"))
            for user_id, prefs in data.items():
                if isinstance(prefs, dict):
                    self.store.put((self.NAMESPACE_PREFIX, user_id), "preferences", prefs)
        except Exception:  # noqa: BLE001
            # Corrupt local store file must never crash the agent
            pass

    def _save_to_disk(self, user_id: str, prefs: dict[str, Any]) -> None:
        try:
            existing: dict[str, Any] = {}
            if self.persist_path.exists():
                existing = json.loads(self.persist_path.read_text(encoding="utf-8"))
            existing[user_id] = prefs
            self.persist_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    def get_preferences(self, user_id: str = "default") -> dict[str, Any]:
        """Retrieve stored preferences (e.g., preferred currency) for a user."""
        item = self.store.get((self.NAMESPACE_PREFIX, user_id), "preferences")
        return dict(item.value) if item and isinstance(item.value, dict) else {}

    def update_preferences(self, user_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Merge preference updates into the LangGraph Store and persist."""
        current = self.get_preferences(user_id)
        merged = {**current, **{k: v for k, v in updates.items() if v is not None}}
        self.store.put((self.NAMESPACE_PREFIX, user_id), "preferences", merged)
        self._save_to_disk(user_id, merged)
        return merged
