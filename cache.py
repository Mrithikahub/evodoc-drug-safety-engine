import hashlib
import json
import time
from typing import Dict, List, Optional, Tuple

from models import DrugSafetyResponse


class InMemoryCache:
    def __init__(self, ttl: int = 3600) -> None:
        self.ttl = ttl
        self._store: Dict[str, DrugSafetyResponse] = {}
        self._timestamps: Dict[str, float] = {}

    def _make_key(self, proposed_medicines: List[str], current_medications: List[str]) -> str:
        payload = {
            "proposed": sorted(m.lower().strip() for m in proposed_medicines),
            "current": sorted(m.lower().strip() for m in current_medications),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()

    def get(self, proposed_medicines: List[str], current_medications: List[str]) -> Optional[DrugSafetyResponse]:
        key = self._make_key(proposed_medicines, current_medications)
        if key not in self._store:
            return None
        if time.monotonic() - self._timestamps[key] > self.ttl:
            del self._store[key]
            del self._timestamps[key]
            return None
        return self._store[key]

    def set(self, proposed_medicines: List[str], current_medications: List[str], response: DrugSafetyResponse) -> None:
        key = self._make_key(proposed_medicines, current_medications)
        self._store[key] = response
        self._timestamps[key] = time.monotonic()

    def clear_expired(self) -> int:
        now = time.monotonic()
        expired = [k for k, ts in self._timestamps.items() if now - ts > self.ttl]
        for key in expired:
            del self._store[key]
            del self._timestamps[key]
        return len(expired)

    def size(self) -> int:
        self.clear_expired()
        return len(self._store)


# Module-level singleton — import and use directly
cache = InMemoryCache()
