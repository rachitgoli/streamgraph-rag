"""Event schema shared by simulator, processor, and API.

Every event carries a stable event_id (dedup key) and event_time
(watermark / late-event handling). Keep this file dependency-free so
all three components can import it.
"""
import json
from dataclasses import asdict, dataclass
from datetime import datetime


@dataclass(frozen=True)
class Event:
    event_id: str          # globally unique; dedup key
    event_time: datetime   # when it happened, not when we saw it
    entity_id: str         # partition key
    entity_type: str       # "user" or "product"
    entity_name: str
    relation: str          # "BOUGHT", "MADE_BY", "REVIEWED", "FOLLOWS"
    target_id: str
    target_type: str       # "product", "brand" or "user"
    target_name: str

    def to_json(self) -> str:
        """Wire format: one flat JSON object, event_time as ISO 8601."""
        return json.dumps({**asdict(self), "event_time": self.event_time.isoformat()})

    @classmethod
    def from_json(cls, raw: str | bytes) -> "Event":
        data = json.loads(raw)
        data["event_time"] = datetime.fromisoformat(data["event_time"])
        return cls(**data)
