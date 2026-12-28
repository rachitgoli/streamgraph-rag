"""Event schema shared by simulator, processor, and API.

Every event carries a stable event_id (dedup key) and event_time
(watermark / late-event handling). Keep this file dependency-free so
all three components can import it.
"""
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Event:
    event_id: str          # globally unique; dedup key
    event_time: datetime   # when it happened, not when we saw it
    entity_id: str         # partition key
    entity_type: str       # e.g. "user", "product", "order"
    entity_name: str
    relation: str          # e.g. "purchased", "viewed", "follows"
    target_id: str
    target_type: str
    target_name: str
