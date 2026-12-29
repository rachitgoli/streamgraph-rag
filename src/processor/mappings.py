"""Domain model: what each real estate event means for the graph.

Nodes: property, owner (person or LLC), neighborhood, school, agent.

Edges (edges.relation):
    owner     OWNS            property      closed when ownership changes
    property  IN              neighborhood
    property  NEAR            school
    agent     LISTED          property      closed on sale or relisting
    owner     CO_INVESTS_WITH owner         one edge, smaller id first;
                                            from purchases with several buyers

There is at most one open edge (valid_to IS NULL) per (src, relation, dst).
Prices, rent, status, permits and the like are facts: (entity, attribute,
value, event_id, valid_from). Edges and facts both keep the event_id that
produced them, so answers can cite it.

Delivery concerns (dedup, lateness, offsets) live in processor.py, not here.
"""
from __future__ import annotations

from dataclasses import fields
from itertools import combinations

from src.schema import (
    EVENT_TYPES, LISTING_CREATED, OWNER_KINDS, PERMIT_FILED, PRICE_CHANGED, RENT_CHANGED,
    RENT_LISTED, STATUS_CHANGED, STATUSES, TAX_ASSESSED, Event, Ref,
)

OWNS = "OWNS"
IN = "IN"
NEAR = "NEAR"
LISTED = "LISTED"
CO_INVESTS_WITH = "CO_INVESTS_WITH"

AMOUNT_ATTRIBUTE = {
    TAX_ASSESSED: "assessed_value",
    LISTING_CREATED: "list_price",
    PRICE_CHANGED: "list_price",
    RENT_LISTED: "rent",
    RENT_CHANGED: "rent",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text(value: object) -> bool:
    return isinstance(value, str) and bool(value) and "\x00" not in value


def _refs(event: Event) -> list[Ref]:
    single = [ref for ref in (event.property_ref, event.neighborhood, event.agent) if ref]
    return single + list(event.schools) + list(event.owners)


def validate(event: Event) -> None:
    """Raise ValueError unless the event can be applied."""
    _require(_text(event.event_id), "event_id must be a non-empty string")
    _require(event.event_time.utcoffset() is not None, "event_time needs a timezone")
    _require(event.event_type in EVENT_TYPES, f"unknown event_type {event.event_type!r}")
    for ref in _refs(event):
        _require(_text(ref.id) and _text(ref.name), "every reference needs an id and a name")
    for owner in event.owners:
        _require(owner.kind in OWNER_KINDS, "owner kind must be person or llc")
    for field in fields(Event):
        value = getattr(event, field.name)
        if field.name in ("property_type", "permit_type") and value is not None:
            _require(_text(value), f"{field.name} must be a non-empty string")

    sold = event.event_type == STATUS_CHANGED and event.status == "sold"
    if event.event_type in AMOUNT_ATTRIBUTE or sold:
        _require(type(event.amount) is int and event.amount > 0, "amount must be a positive integer")
    if event.event_type in (TAX_ASSESSED, LISTING_CREATED):
        _require(event.neighborhood is not None, "neighborhood is required")
    if event.event_type == TAX_ASSESSED or sold:
        _require(bool(event.owners), "owners are required")
    if event.event_type == LISTING_CREATED:
        _require(event.agent is not None, "agent is required")
    if event.event_type == STATUS_CHANGED:
        _require(event.status in STATUSES, f"status must be one of {STATUSES}")
    if event.event_type == PERMIT_FILED:
        _require(event.permit_type is not None, "permit_type is required")


def apply_event(tx, event: Event) -> None:
    """Write one event's entities, edges and facts inside the caller's transaction."""
    prop, at, event_id = event.property_ref, event.event_time, event.event_id
    owners = {owner.id: owner for owner in event.owners}

    entities = {prop.id: ("property", prop.name)}
    if event.neighborhood:
        entities[event.neighborhood.id] = ("neighborhood", event.neighborhood.name)
    if event.agent:
        entities[event.agent.id] = ("agent", event.agent.name)
    entities.update({school.id: ("school", school.name) for school in event.schools})
    entities.update({owner.id: ("owner", owner.name) for owner in owners.values()})
    # Sorted so that concurrent processors lock rows in the same order.
    for entity_id, (entity_type, name) in sorted(entities.items()):
        tx.upsert_entity(entity_id, entity_type, name, seen_at=at)

    def fact(attribute: str, value, entity_id: str = prop.id, once: bool = False) -> None:
        tx.add_fact(entity_id, attribute, value, event_id, at, once=once)

    if event.neighborhood:
        tx.link(prop.id, event.neighborhood.id, IN, event_id, at)
    for school in event.schools:
        tx.link(prop.id, school.id, NEAR, event_id, at)

    sold = event.event_type == STATUS_CHANGED and event.status == "sold"
    if event.event_type == LISTING_CREATED:
        tx.end_edges(prop.id, LISTED, at)  # a property has one live listing
        tx.link(event.agent.id, prop.id, LISTED, event_id, at)
        fact("status", "active")
    elif sold:
        tx.end_edges(prop.id, LISTED, at)

    if owners:
        tx.set_owners(prop.id, sorted(owners), event_id, at)
        for owner in owners.values():
            fact("kind", owner.kind, entity_id=owner.id, once=True)
        # Only from purchases: two names on a tax record may just be a couple.
        if sold:
            for a, b in combinations(sorted(owners), 2):
                tx.link(a, b, CO_INVESTS_WITH, event_id, at)

    if event.property_type:
        fact("property_type", event.property_type, once=True)
    if event.event_type in AMOUNT_ATTRIBUTE:
        fact(AMOUNT_ATTRIBUTE[event.event_type], event.amount)
    if event.event_type == STATUS_CHANGED:
        fact("status", event.status)
    if sold:
        fact("sale_price", event.amount)
    if event.event_type == PERMIT_FILED:
        fact("permit", event.permit_type)
