import json
from pathlib import Path
from typing import Any, Dict, Optional


class VLMResponseCache:
    """Persistent JSONL key-value cache to avoid redundant VLM calls across seeds & ablations."""

    def __init__(self, cache_path: str) -> None:
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._store: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    key = entry.get("key")
                    val = entry.get("value")
                    if key is not None and isinstance(val, dict):
                        self._store[key] = val
                except json.JSONDecodeError:
                    continue

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        return self._store.get(key)

    def set(self, key: str, value: Dict[str, Any]) -> None:
        self._store[key] = value
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")

    def __len__(self) -> int:
        return len(self._store)
