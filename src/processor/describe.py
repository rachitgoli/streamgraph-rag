"""The text that gets embedded, and when it is re-embedded.

Text is built from the current state in the database, never from one event, so
an out-of-order event cannot leave an old price in the vector. Owner names and
other relationships are left out on purpose: edges answer "who owns what"
exactly, and they change with every sale.

Amounts are rounded, and an entity is re-embedded only when its text changes.
"""
from __future__ import annotations

from src.embeddings import Embedder
from src.schema import Event


def _money(amount: float, step: int) -> str:
    return f"${round(amount / step) * step:,}"


def _kind(property_type: str) -> str:
    return "single family home" if property_type == "single_family" else property_type.replace("_", " ")


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def property_description(home: dict) -> str:
    """`home`: address, neighborhood, schools, owner_kinds, facts (current values)."""
    facts = {name: fact["value"] for name, fact in home["facts"].items()}
    kind = _kind(facts["property_type"]) if "property_type" in facts else "property"
    where = f" in {home['neighborhood']}, Virginia" if home["neighborhood"] else ""
    parts = [f"{home['address']}.", f"{kind.capitalize()}{where}."]
    if home["schools"]:
        parts.append(f"Near {_and(home['schools'])}.")

    if facts.get("status") in ("active", "pending") and "list_price" in facts:
        state = "Listed for sale" if facts["status"] == "active" else "Sale pending"
        parts.append(f"{state}, asking about {_money(facts['list_price'], 10_000)}.")
    valuations = [
        (home["facts"][name]["since"], name == "sale_price", name)
        for name in ("sale_price", "assessed_value") if name in facts
    ]
    if valuations:
        latest = max(valuations)[2]
        verb = "Last sold for" if latest == "sale_price" else "Assessed at"
        parts.append(f"{verb} about {_money(facts[latest], 10_000)}.")
    if "rent" in facts:
        parts.append(f"Rented for about {_money(facts['rent'], 100)} a month.")
    if "permit" in facts:
        parts.append(f"Latest permit: {facts['permit']}.")
    if home["owner_kinds"]:
        owners = ["an LLC" if k == "llc" else "a person" for k in home["owner_kinds"]]
        parts.append(f"Owned by {_and(owners)}.")
    return " ".join(parts)


def neighborhood_profile(hood: dict) -> str:
    """`hood`: name, property_types (most common first), median_assessed, schools."""
    parts = [f"{hood['name']}, a neighborhood in Northern Virginia."]
    if hood["property_types"]:
        parts.append(f"Homes, most common first: {', '.join(_kind(t) for t in hood['property_types'])}.")
    if hood["median_assessed"]:
        parts.append(f"Typical assessed value about {_money(hood['median_assessed'], 50_000)}.")
    if hood["schools"]:
        parts.append(f"Schools: {', '.join(hood['schools'])}.")
    return " ".join(parts)


def embed_entities(tx, targets: list[tuple[str, str]], embedder: Embedder) -> int:
    """Re-embed those (id, type) pairs whose text changed. Returns how many."""
    changed = []
    for entity_id, entity_type in targets:
        if entity_type == "property":
            text = property_description(tx.property_summary(entity_id))
        else:
            text = neighborhood_profile(tx.neighborhood_summary(entity_id))
        if text != tx.embedded_description(entity_id):
            changed.append((entity_id, text))
    if changed:
        vectors = embedder.encode([text for _, text in changed])
        for (entity_id, text), vector in zip(changed, vectors):
            tx.save_embedding(entity_id, text, vector)
    return len(changed)


def refresh_embeddings(tx, event: Event, embedder: Embedder) -> None:
    """Bring the vectors an event touched up to date, in its transaction."""
    targets = [(event.property_ref.id, "property")]
    if event.neighborhood:
        targets.append((event.neighborhood.id, "neighborhood"))
    embed_entities(tx, targets, embedder)


def backfill(store, embedder: Embedder, batch: int = 200) -> int:
    """Embed entities that have no vector yet (data from before embeddings)."""
    total = 0
    while True:
        with store.transaction() as tx:
            targets = tx.unembedded(batch)
            if not targets:
                return total
            total += embed_entities(tx, targets, embedder)
