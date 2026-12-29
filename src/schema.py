"""Event schema shared by simulator, processor, and API.

Every event carries a stable event_id (dedup key) and event_time
(watermark / late-event handling). Keep this file dependency-free so
all three components can import it.

Every event is about one property. Which optional fields it needs depends on
event_type; the processor validates that (src/processor/mappings.py).

    tax_assessed     neighborhood, owners (of record), amount (assessed value)
    listing_created  neighborhood, agent, amount (asking price)
    price_changed    amount (new asking price)
    status_changed   status: active | pending | sold
                     (sold also needs owners = buyers, amount = sale price)
    rent_listed      amount (monthly rent)
    rent_changed     amount (monthly rent)
    permit_filed     permit_type

Amounts are whole US dollars.
"""
import json
from dataclasses import asdict, dataclass
from datetime import datetime

TAX_ASSESSED = "tax_assessed"
LISTING_CREATED = "listing_created"
PRICE_CHANGED = "price_changed"
STATUS_CHANGED = "status_changed"
RENT_LISTED = "rent_listed"
RENT_CHANGED = "rent_changed"
PERMIT_FILED = "permit_filed"
EVENT_TYPES = (
    TAX_ASSESSED, LISTING_CREATED, PRICE_CHANGED, STATUS_CHANGED,
    RENT_LISTED, RENT_CHANGED, PERMIT_FILED,
)
STATUSES = ("active", "pending", "sold")
OWNER_KINDS = ("person", "llc")


@dataclass(frozen=True)
class Ref:
    """A pointer to another entity named in an event."""
    id: str
    name: str
    kind: str | None = None  # owners only: "person" or "llc"


@dataclass(frozen=True)
class Event:
    event_id: str             # globally unique; dedup key
    event_time: datetime      # when it happened, not when we saw it
    event_type: str
    property_ref: Ref         # the property; its id is the partition key
    neighborhood: Ref | None = None
    schools: tuple[Ref, ...] = ()
    owners: tuple[Ref, ...] = ()
    agent: Ref | None = None
    property_type: str | None = None  # "condo", "townhouse", "single_family"
    amount: int | None = None
    status: str | None = None
    permit_type: str | None = None

    def to_json(self) -> str:
        """Wire format: one JSON object, event_time as ISO 8601."""
        return json.dumps({**asdict(self), "event_time": self.event_time.isoformat()})

    @classmethod
    def from_json(cls, raw: str | bytes) -> "Event":
        data = json.loads(raw)
        data["event_time"] = datetime.fromisoformat(data["event_time"])
        data["property_ref"] = Ref(**data["property_ref"])
        for name in ("neighborhood", "agent"):
            if data.get(name) is not None:
                data[name] = Ref(**data[name])
        for name in ("schools", "owners"):
            data[name] = tuple(Ref(**ref) for ref in data.get(name, ()))
        return cls(**data)
