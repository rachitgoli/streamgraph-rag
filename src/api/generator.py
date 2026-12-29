"""Turn a context pack into a cited answer.

Backends (GENERATOR_BACKEND):
    mock     default. Deterministic text built from the pack. No model, $0.
    ollama   optional local model rewrites the mock's answer (OLLAMA_HOST,
             OLLAMA_MODEL).
    api      stub for a hosted model. Not wired up, so nothing can cost money.

Every [n] in an answer points to a citation, and every citation is an event in
the pack. If a backend fails, or its answer cannot be tied to the evidence, the
mock answer is returned with a warning saying why.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Protocol


@dataclass
class Answer:
    text: str
    citations: list[dict]  # {ref, event_id, at, shows}
    generator: str
    warnings: list[str] = field(default_factory=list)


class GeneratorUnavailable(RuntimeError):
    """This backend could not produce a usable answer."""


class Generator(Protocol):
    name: str

    def generate(self, pack: dict) -> Answer: ...


# --- mock ---

def _money(amount: int) -> str:
    return f"${amount:,}"


def _day(at: datetime) -> str:
    return f"{at:%b} {at.day}, {at.year}"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def marker(refs: list[int]) -> str:
    """[3, 4, 5, 9] -> "[3–5, 9]"."""
    runs: list[list[int]] = []
    for ref in sorted(set(refs)):
        if runs and ref == runs[-1][1] + 1:
            runs[-1][1] = ref
        else:
            runs.append([ref, ref])
    return "[" + ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in runs) + "]"


class _Citer:
    """Numbers the events behind the facts an answer actually uses."""

    def __init__(self, pack: dict) -> None:
        self.names = pack["names"]
        self.facts: dict[tuple[str, str], list[dict]] = {}
        for fact in pack["facts"]:
            self.facts.setdefault((fact["subject"], fact["predicate"]), []).append(fact)
        self.sources: dict[str, dict] = {}

    def short(self, entity_id: str) -> str:
        return self.names[entity_id].split(",")[0]

    def get(self, subject: str, predicate: str, obj=None, event_id: str | None = None) -> dict | None:
        """The current fact, or the one from a given event."""
        for fact in self.facts.get((subject, predicate), []):
            if obj is not None and fact["object"] != obj:
                continue
            if fact["event_id"] == event_id if event_id else fact["current"]:
                return fact
        return None

    def __call__(self, *facts: dict | None) -> str:
        refs = []
        for fact in facts:
            if fact is None:
                continue
            source = self.sources.setdefault(fact["event_id"], {
                "ref": len(self.sources) + 1, "event_id": fact["event_id"], "at": fact["at"], "shows": []})
            statement = self._statement(fact)
            if statement not in source["shows"]:
                source["shows"].append(statement)
            refs.append(source["ref"])
        return marker(refs) if refs else ""

    def _statement(self, fact: dict) -> str:
        subject, value = self.short(fact["subject"]), fact["object"]
        match fact["predicate"]:
            case "OWNS":
                return f"{subject} owns {self.short(value)}"
            case "IN":
                return f"{subject} is in {self.short(value)}"
            case "kind":
                return f"{subject} is {'an LLC' if value == 'llc' else 'a person'}"
            case "property_type":
                return f"{subject} is a {value.replace('_', ' ')}"
            case "list_price":
                return f"{subject}: asking {_money(value)}"
            case "sale_price":
                return f"{subject}: sold for {_money(value)}"
            case "assessed_value":
                return f"{subject}: assessed at {_money(value)}"
            case "rent":
                return f"{subject}: rent {_money(value)} a month"
            case "permit":
                return f"{subject}: permit for {value}"
            case predicate:
                return f"{subject}: {predicate} {value}"


class MockGenerator:
    name = "mock"

    def generate(self, pack: dict) -> Answer:
        cite = _Citer(pack)
        if pack["stream_time"] is None:
            lines = ["The graph is empty. Start `make process`, then `make simulate`."]
        elif pack["mode"] == "search":
            lines = self._search(pack, cite)
        elif pack["filters"]["price_cut"]:
            lines = self._price_cuts(pack, cite)
        else:
            lines = self._owners(pack, cite)
        return Answer("\n".join(lines), list(cite.sources.values()), self.name)

    def _headline(self, pack: dict, count: int, noun: str) -> str:
        when = f"as of {_day(pack['stream_time'])}"
        if not count:
            return f"No {noun} matches ({pack['understood_as']}), {when}."
        verb = "matches" if count == 1 else "match"
        return f"{_plural(count, noun)} {verb} ({pack['understood_as']}), {when}."

    def _owner_lines(self, cite: _Citer, owner_id: str, owner: dict, property_id: str) -> str:
        kind = cite.get(owner_id, "kind")
        label = {"llc": "an LLC", "person": "a person"}.get(owner["kind"], "kind unknown")
        owns = cite.get(owner_id, "OWNS", obj=property_id)
        return f"   Owner: {cite.names[owner_id]}, {label} {cite(owns, kind)}"

    def _rental_line(self, cite: _Citer, owner_id: str, owner: dict) -> str:
        evidence = []
        for property_id in owner["rentals"]:
            evidence += [cite.get(owner_id, "OWNS", obj=property_id), cite.get(property_id, "rent")]
        rentals = _plural(len(owner["rentals"]), "rented home")
        if not owner["rentals"]:
            return f"   {rentals}"
        return f"   {rentals}, {_money(owner['monthly_rent'])} a month in total {cite(*evidence)}"

    def _price_cuts(self, pack: dict, cite: _Citer) -> list[str]:
        lines = [self._headline(pack, pack["total_matches"], "home")]
        shown_owners: set[str] = set()
        for number, match in enumerate(pack["matches"], 1):
            home, cut = match["property_id"], match["price_cut"]
            in_hood = cite.get(home, "IN")
            where = f", {cite.short(in_hood['object'])} {cite(in_hood)}" if in_hood else ""
            prices = cite(cite.get(home, "list_price", event_id=cut["was_event_id"]),
                          cite.get(home, "list_price", event_id=cut["now_event_id"]))
            percent = 100 * (cut["was"] - cut["now"]) / cut["was"]
            lines += ["", f"{number}. {cite.short(home)}{where}",
                      f"   Price cut from {_money(cut['was'])} to {_money(cut['now'])} "
                      f"({percent:.1f}% lower) on {_day(cut['now_at'])} {prices}"]
            for owner_id in match["owner_ids"]:
                owner = pack["owners"][owner_id]
                lines.append(self._owner_lines(cite, owner_id, owner, home))
                if pack["filters"]["min_rentals"] is not None and owner_id not in shown_owners:
                    lines.append(self._rental_line(cite, owner_id, owner))
                shown_owners.add(owner_id)
        if pack["total_matches"] > len(pack["matches"]):
            lines += ["", f"Showing the {len(pack['matches'])} newest price cuts."]
        return lines

    def _owners(self, pack: dict, cite: _Citer) -> list[str]:
        lines = [self._headline(pack, pack["total_owners"], "owner")]
        for number, (owner_id, owner) in enumerate(pack["owners"].items(), 1):
            label = {"llc": "an LLC", "person": "a person"}.get(owner["kind"], "kind unknown")
            # Cited in reading order, so the numbers run top to bottom.
            lines += ["", f"{number}. {cite.names[owner_id]}, {label} {cite(cite.get(owner_id, 'kind'))}",
                      self._rental_line(cite, owner_id, owner),
                      f"   {_plural(owner['home_count'], 'matching home')}, for example:"]
            lines += [f"      {cite.short(p)} {cite(cite.get(owner_id, 'OWNS', obj=p))}" for p in owner["homes"]]
        if pack["total_owners"] > len(pack["owners"]):
            lines += ["", f"Showing the {len(pack['owners'])} owners with the most rentals."]
        return lines

    def _search(self, pack: dict, cite: _Citer) -> list[str]:
        if not pack["seeds"]:
            return ["No homes have embeddings yet. Run `make process` once to embed the graph."]
        lines = ["I found no condition I can check exactly, so these are the closest homes by description. "
                 "This is not a complete list."]
        for number, seed in enumerate(pack["seeds"], 1):
            home = seed["property_id"]
            kind, hood = cite.get(home, "property_type"), cite.get(home, "IN")
            what = kind["object"].replace("_", " ") if kind else "property"
            where = f" in {cite.short(hood['object'])}" if hood else ""
            lines += ["", f"{number}. {cite.short(home)}: {what}{where} {cite(kind, hood)}"]

            status, asking = cite.get(home, "status"), cite.get(home, "list_price")
            if status and status["object"] in ("active", "pending") and asking:
                state = "Listed for sale" if status["object"] == "active" else "Sale pending"
                lines.append(f"   {state}, asking {_money(asking['object'])} {cite(asking)}")
            sale, assessed = cite.get(home, "sale_price"), cite.get(home, "assessed_value")
            if sale:
                lines.append(f"   Last sold for {_money(sale['object'])} {cite(sale)}")
            elif assessed:
                lines.append(f"   Assessed at {_money(assessed['object'])} {cite(assessed)}")
            rent = cite.get(home, "rent")
            if rent:
                lines.append(f"   Rented for {_money(rent['object'])} a month {cite(rent)}")
            permit = cite.get(home, "permit")
            if permit:
                lines.append(f"   Latest permit: {permit['object']} {cite(permit)}")

            for fact in pack["facts"]:
                if fact["predicate"] == "OWNS" and fact["object"] == home and fact["current"]:
                    owner = fact["subject"]
                    lines.append(f"   Owner: {cite.names[owner]} {cite(fact)}")
                    others = [f for f in pack["facts"] if f["predicate"] == "OWNS" and f["current"]
                              and f["subject"] == owner and f["object"] != home]
                    if others:
                        shown = "; ".join(f"{cite.short(f['object'])} {cite(f)}" for f in others[:3])
                        lines.append(f"   The same owner also holds: {shown}")
        return lines


# --- optional backends ---

# The worked example matters: without it llama3.2 (3B) drops the markers.
PROMPT = """Rewrite the TEXT as a short reply to the QUESTION.
Markers such as [1] or [2–3] are the proof for each claim. Every sentence you write
must keep the markers from the lines it came from. Use only what is in the TEXT.

Example
TEXT:
1 home matches.
1. 12 Oak St [1]
   Price cut from $500,000 to $480,000 [2–3]
   Owner: Acme LLC, an LLC [4]
REPLY:
One home matches: 12 Oak St [1]. Its price was cut from $500,000 to $480,000 [2–3]. The owner is Acme LLC [4].

QUESTION: {question}
TEXT:
{draft}
REPLY:
"""

_MARKER = re.compile(r"\[\s*(\d+(?:\s*[–-]\s*\d+)?(?:\s*,\s*\d+(?:\s*[–-]\s*\d+)?)*)\s*\]")


def cited_refs(text: str) -> set[int]:
    refs: set[int] = set()
    for group in _MARKER.findall(text):
        for part in group.split(","):
            first, _, last = part.replace("–", "-").partition("-")
            low, high = int(first), int(last or first)
            refs.update(range(low, min(high, low + 10_000) + 1))
    return refs


class OllamaGenerator:
    name = "ollama"

    def __init__(self, host: str, model: str, timeout: float = 120) -> None:
        self.host, self.model, self.timeout = host.rstrip("/"), model, timeout

    def complete(self, prompt: str) -> str:
        # Small context and a short keep_alive: the model shares 8 GB laptops
        # with Docker and the embedding model, and these prompts are short.
        body = json.dumps({"model": self.model, "prompt": prompt, "stream": False, "keep_alive": "1m",
                           "options": {"temperature": 0, "seed": 0, "num_ctx": 4096}}).encode()
        request = urllib.request.Request(
            f"{self.host}/api/generate", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)["response"].strip()
        except (OSError, ValueError, KeyError) as exc:
            raise GeneratorUnavailable(f"Ollama request failed ({exc})") from exc

    def generate(self, pack: dict) -> Answer:
        # Open questions list near matches, and llama3.2 called them exact ones
        # ("rented townhouses with a new deck" for condos without a deck). The
        # checks below cannot catch that, so the model only rewords exact results.
        if pack["mode"] == "search":
            raise GeneratorUnavailable("not used for open questions, where it can overstate the matches")
        draft = MockGenerator().generate(pack)
        if not draft.citations:
            return draft  # nothing to cite, so nothing a model may add
        text = self.complete(PROMPT.format(question=pack["query"], draft=draft.text))

        refs = cited_refs(text)
        known = {c["ref"] for c in draft.citations}
        if not refs or refs - known:
            raise GeneratorUnavailable("the model's citations do not match the evidence")
        invented = set(re.findall(r"\$\d[\d,]*\d", text)) - set(re.findall(r"\$\d[\d,]*\d", draft.text))
        if invented:
            raise GeneratorUnavailable(f"the model wrote amounts that are not in the evidence: {sorted(invented)}")
        return Answer(text, [c for c in draft.citations if c["ref"] in refs], self.name)


class ApiGenerator:
    name = "api"

    def generate(self, pack: dict) -> Answer:
        raise GeneratorUnavailable("the api backend is a stub; no hosted model is wired up")


def make_generator(backend: str | None = None) -> Generator:
    backend = (backend or os.environ.get("GENERATOR_BACKEND") or "mock").lower()
    if backend == "mock":
        return MockGenerator()
    if backend == "ollama":
        return OllamaGenerator(os.environ.get("OLLAMA_HOST", "http://localhost:11434"),
                               os.environ.get("OLLAMA_MODEL", "llama3.2"))
    if backend == "api":
        return ApiGenerator()
    raise ValueError(f"GENERATOR_BACKEND must be mock, ollama or api, not {backend!r}")


def answer(generator: Generator, pack: dict) -> Answer:
    try:
        return generator.generate(pack)
    except GeneratorUnavailable as exc:
        fallback = MockGenerator().generate(pack)
        return replace(fallback, warnings=[f"{generator.name}: {exc}. Answered with the mock generator."])
