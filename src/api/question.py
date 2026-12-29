"""Turn a question into conditions the graph can check exactly.

Fixed rules, not a model: the same question always means the same thing, and
the answer reports what was understood, so a missed condition is visible.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_CUT = r"(?:drop\w*|cut\w*|reduc\w*|lower\w*|slash\w*|decreas\w*|fell|fall\w*)"
_PRICE = r"(?:price\w*|asking)"
_PRICE_CUT = re.compile(rf"\b{_CUT}\b[\w\s-]{{0,25}}\b{_PRICE}\b|\b{_PRICE}\b[\w\s-]{{0,25}}\b{_CUT}\b")

_RENTALS = r"(?:rentals?|rental (?:homes|properties|units)|rented (?:homes|properties|units))"
_MIN_RENTALS = [  # (pattern, how much to add to the number)
    (re.compile(rf"(\d+)\s*\+\s*{_RENTALS}"), 0),
    (re.compile(rf"at least (\d+) {_RENTALS}"), 0),
    (re.compile(rf"(\d+) or more {_RENTALS}"), 0),
    (re.compile(rf"(?:more than|over) (\d+) {_RENTALS}"), 1),
]

_PROPERTY_TYPES = {
    "condo": r"\bcondos?\b",
    "townhouse": r"\btown(?:house|home)s?\b",
    "single_family": r"\bsingle[- ]family\b",
}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


@dataclass(frozen=True)
class Filters:
    neighborhood_ids: tuple[str, ...] = ()
    property_types: tuple[str, ...] = ()
    owner_ids: tuple[str, ...] = ()
    owner_kind: str | None = None  # "llc" or "person"
    min_rentals: int | None = None
    price_cut: bool = False
    days: int | None = None  # window for the price cut, in stream time

    @property
    def exact(self) -> bool:
        """True if the question has a condition vector search cannot check."""
        return bool(self.price_cut or self.min_rentals is not None or self.owner_ids)

    def describe(self, neighborhoods: dict[str, str], owners: dict[str, str]) -> str:
        kinds = [t.replace("_", "-") + (" homes" if t == "single_family" else "s") for t in self.property_types]
        what = " or ".join(kinds) or "homes"
        if self.neighborhood_ids:
            what += " in " + " or ".join(neighborhoods[i] for i in self.neighborhood_ids)
        parts = [what]
        if self.price_cut:
            window = f" in the last {self.days} day{'s' if self.days != 1 else ''}" if self.days else ""
            parts.append(f"asking price cut{window}")
        if self.owner_ids:
            parts.append("owned by " + " or ".join(owners[i] for i in self.owner_ids))
        if self.owner_kind:
            parts.append("owner is " + ("an LLC" if self.owner_kind == "llc" else "a person"))
        if self.min_rentals is not None:
            parts.append(f"owner has {self.min_rentals}+ rentals")
        return " · ".join(parts)


def _window(text: str) -> int | None:
    found = re.search(r"\b(?:last|past) (\d+) (day|week|month|year)s?\b", text)
    if found:
        return int(found[1]) * _UNIT_DAYS[found[2]]
    if re.search(r"\btoday\b", text):
        return 1
    found = re.search(r"\b(?:this|last|past) (week|month|year)\b", text)
    return _UNIT_DAYS[found[1]] if found else None


def parse(question: str, neighborhoods: dict[str, str], owners: dict[str, str]) -> Filters:
    """`neighborhoods`: id -> name. `owners`: id -> name, only those named in the question."""
    text = " ".join(question.lower().split())
    for name in owners.values():  # so that "... Homes LLC" is not read as a condition
        text = text.replace(name.lower(), " ")

    min_rentals = None
    for pattern, extra in _MIN_RENTALS:
        found = pattern.search(text)
        if found:
            min_rentals = int(found[1]) + extra
            break

    kind = None
    if re.search(r"\bllcs?\b", text):
        kind = "llc"
    elif re.search(r"\b(?:individuals?|persons?|people)\b", text):
        kind = "person"

    price_cut = bool(_PRICE_CUT.search(text))
    return Filters(
        neighborhood_ids=tuple(sorted(
            i for i, name in neighborhoods.items() if re.search(rf"\b{re.escape(name.lower())}\b", text))),
        property_types=tuple(t for t, pattern in _PROPERTY_TYPES.items() if re.search(pattern, text)),
        owner_ids=tuple(sorted(owners)),
        owner_kind=kind,
        min_rentals=min_rentals,
        price_cut=price_cut,
        days=_window(text) if price_cut else None,
    )
