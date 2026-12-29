"""Synthetic Northern Virginia investment real estate with learnable structure.

All prices, rents, names, addresses and schools are invented. The neighborhood
medians are illustrative simulator parameters, not market statistics.

Generative process
==================

1. World (fixed for a given seed and config)
   - 8 neighborhoods, each with a median price and 4 schools.
   - Properties have a neighborhood, a type (condo, townhouse, single_family),
     a market value = neighborhood median * type multiplier * log-normal noise,
     and lie NEAR one elementary and one middle or high school.
   - Agents each work 2 neighborhoods.
   - Owners have a latent strategy that is never emitted:
     * landlord: has 2-3 home neighborhoods, buys repeatedly, rents out,
       rarely sells;
     * flipper: has 2-3 home neighborhoods, buys only below the neighborhood
       median, files a permit, relists renovated within months;
     * occupant: buys exactly once.
     Each investor has one regular partner of the same strategy, preferably
     with a shared home neighborhood. Owner IDs are hashes, so they do not
     encode strategy; names and LLC-ness hint at it, as real records would.

2. Events (an endless sequence of true events)
   - County roll first: one tax_assessed per property, naming the owner of
     record (a landlord in `initial_landlord_share` of homes in their areas,
     otherwise an occupant).
   - Then time advances one event at a time. A scheduled step that is due is
     emitted; otherwise something new starts: a sale, a rent update, a tax
     reassessment or an unrelated permit.
   - A sale: listing_created -> maybe price_changed -> status_changed pending
     (occasionally back to active) -> status_changed sold.
   - The buyer depends on price and neighborhood. Below the median: flipper
     45%, landlord 25%, occupant 30%. Otherwise: landlord 25%, occupant 75%.
     An investor buyer is drawn, by log-normal activity weight, from those
     whose homes include the neighborhood with probability `home_affinity`,
     otherwise from all. With `co_invest_rate` their partner buys with them.
   - After a sale: a landlord lists it for rent; a flipper files a permit,
     which raises its value, and relists it 45-150 days after filing.

3. Time
   - Simulated clock from `start_time`, never the wall clock. The county roll
     is a bulk load (seconds apart); after it, events are hours apart.

4. Delivery faults (applied on top; the true events do not change)
   - Late: a `late_rate` share of events is held back until the newest
     delivered event_time is at least Uniform(late_min_s, late_max_s) ahead.
     event_time is not edited.
   - Duplicate: identical copies, same event_id, redelivered soon after.
     `duplicate_rate` is the share of all deliveries that are copies.
   - On-time originals arrive in event_time order, so a processor allowing
     less than `late_min_s` of lateness rejects exactly the late events
     (copies of on-time events are caught by dedup before that check).

Why it is learnable: where a landlord or flipper buys next follows where they
already own, and partners buy together. home_affinity = 0 removes the
neighborhood signal; the tests use that as a negative control.

Replays: the same seed and config give the same event_ids, so running twice
into one database is a no-op after dedup. Reset the database before changing
the seed or config.
"""
from __future__ import annotations

import hashlib
import heapq
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import accumulate, count, product as cartesian
from random import Random
from string import ascii_uppercase

from src.schema import (
    LISTING_CREATED, PERMIT_FILED, PRICE_CHANGED, RENT_CHANGED, RENT_LISTED,
    STATUS_CHANGED, TAX_ASSESSED, Event, Ref,
)

LANDLORD = "landlord"
FLIPPER = "flipper"
OCCUPANT = "occupant"

# Illustrative medians for the simulator, not market data.
NEIGHBORHOODS: dict[str, int] = {
    "Ashburn": 750_000,
    "Reston": 660_000,
    "Herndon": 640_000,
    "Sterling": 600_000,
    "Leesburg": 700_000,
    "Centreville": 570_000,
    "Chantilly": 720_000,
    "Fairfax": 800_000,
}
# type: (price multiplier, share of properties)
PROPERTY_TYPES = {"condo": (0.6, 0.20), "townhouse": (0.9, 0.35), "single_family": (1.3, 0.45)}
PERMITS = ("kitchen remodel", "bathroom remodel", "roof replacement", "deck", "HVAC", "basement finish")
MONTHLY_RENT_RATIO = 0.0042  # illustrative

STREETS = (
    "Alder", "Birch Hollow", "Cedar Run", "Dogwood", "Elm Grove", "Fox Mill", "Gray Heron", "Holly Knoll",
    "Ivy Spring", "Juniper", "Kestrel", "Laurel Hill", "Maple Glen", "Nightingale", "Oak Crest", "Pine Ridge",
)
SUFFIXES = ("Ct", "Dr", "Ln", "Way", "Pl", "Ter")
SCHOOL_NAMES = ("Cardinal", "Sycamore", "Meadowlark", "Hawthorn", "Bluebell", "Redbud", "Foxglove", "Willow")
SCHOOL_LEVELS = ("Elementary", "Elementary", "Middle", "High")
FIRST_NAMES = (
    "Ada", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jonas",
    "Kavya", "Liam", "Mei", "Noah", "Olga", "Priya", "Quinn", "Rosa", "Sam", "Tara",
    "Umar", "Vera", "Wes", "Yuki", "Zane",
)
LAST_NAMES = (
    "Abbott", "Banerjee", "Castro", "Dubois", "Evans", "Fischer", "Garcia", "Huang", "Ivanov", "Jensen",
    "Kapoor", "Lopez", "Moreau", "Nakamura", "Okafor", "Patel", "Quigley", "Rossi", "Silva", "Tanaka",
)
LLC_STEMS = ("Blue Ridge", "Potomac", "Piedmont", "Shenandoah", "Old Dominion", "Catoctin", "Bull Run", "Goose Creek", "Tidewater", "Summit")
LLC_NOUNS = ("Holdings", "Homes", "Properties", "Capital", "Partners", "Realty Group", "Ventures", "Residential")


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    n_properties: int = 800
    n_landlords: int = 40
    n_flippers: int = 24
    n_agents: int = 24
    home_affinity: float = 0.9           # P(investor buys from those local to the area)
    co_invest_rate: float = 0.15
    initial_landlord_share: float = 0.2
    duplicate_rate: float = 0.05
    late_rate: float = 0.02
    catalog_gap_s: float = 30.0
    mean_gap_s: float = 7200.0
    duplicate_max_s: float = 120.0
    late_min_s: float = 600.0
    late_max_s: float = 3600.0
    start_time: datetime = datetime(2025, 1, 1, tzinfo=timezone.utc)

    def __post_init__(self) -> None:
        for name in ("home_affinity", "co_invest_rate", "initial_landlord_share", "late_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= self.duplicate_rate <= 0.5:
            raise ValueError("duplicate_rate must be between 0 and 0.5")
        if self.late_rate == 1:
            raise ValueError("late_rate must be below 1: lateness is relative to on-time events")
        if min(self.n_landlords, self.n_flippers, self.n_agents) < len(NEIGHBORHOODS):
            raise ValueError("need at least one landlord, flipper and agent per neighborhood")
        if self.n_properties < len(NEIGHBORHOODS):
            raise ValueError("need at least one property per neighborhood")
        if self.catalog_gap_s <= 0 or self.mean_gap_s <= 0 or self.duplicate_max_s < 0:
            raise ValueError("gaps must be positive and duplicate_max_s non-negative")
        if not 0 < self.late_min_s <= self.late_max_s:
            raise ValueError("need 0 < late_min_s <= late_max_s")


@dataclass(frozen=True)
class Property:
    ref: Ref
    neighborhood: str
    property_type: str
    value: int
    schools: tuple[Ref, ...]


@dataclass(frozen=True)
class Delivery:
    """An event as it arrives. The flags are ground truth and never sent."""
    event: Event
    is_duplicate: bool
    is_late: bool


def median_price(neighborhood: str, property_type: str) -> int:
    return round(NEIGHBORHOODS[neighborhood] * PROPERTY_TYPES[property_type][0])


def _round(amount: float, step: int = 1000) -> int:
    return max(step, round(amount / step) * step)


def _balanced(rng: Random, labels: tuple[str, ...], n: int) -> list[str]:
    """n labels in near-equal counts, in random order so IDs leak nothing."""
    out = [labels[i % len(labels)] for i in range(n)]
    rng.shuffle(out)
    return out


class World:
    """The fixed cast, plus latent labels (for tests and evals only)."""

    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        rng = Random(f"{cfg.seed}:world")
        hoods = tuple(NEIGHBORHOODS)

        self.neighborhoods = {h: Ref(f"hood-{h.lower()}", h) for h in hoods}
        self.schools: dict[str, list[Ref]] = {
            hood: [
                Ref(f"school-{hood.lower()}-{i + 1}", f"{hood} {name} {level}")
                for i, (name, level) in enumerate(zip(rng.sample(SCHOOL_NAMES, 4), SCHOOL_LEVELS))
            ]
            for hood in hoods
        }

        addresses = [f"{street} {suffix}" for street, suffix in cartesian(STREETS, SUFFIXES)]
        types = tuple(PROPERTY_TYPES)
        shares = [share for _, share in PROPERTY_TYPES.values()]
        self.properties: list[Property] = []
        for i, hood in enumerate(_balanced(rng, hoods, cfg.n_properties)):
            kind = rng.choices(types, weights=shares)[0]
            elementary = rng.choice(self.schools[hood][:2])
            upper = rng.choice(self.schools[hood][2:])
            self.properties.append(Property(
                ref=Ref(f"prop-{i:05d}", f"{100 + i} {rng.choice(addresses)}, {hood}, VA"),
                neighborhood=hood,
                property_type=kind,
                value=_round(median_price(hood, kind) * rng.lognormvariate(0, 0.15)),
                schools=(elementary, upper),
            ))
        self.property_by_id = {p.ref.id: p for p in self.properties}

        self.strategy: dict[str, str] = {}
        self.homes: dict[str, tuple[str, ...]] = {}
        self.partner: dict[str, Ref] = {}
        llc_names = [f"{a} {b} LLC" for a, b in cartesian(LLC_STEMS, LLC_NOUNS)]
        rng.shuffle(llc_names)
        # One list for every person, so no two owners share a name by accident.
        self.person_names = [
            f"{first} {initial}. {last}"
            for first, initial, last in cartesian(FIRST_NAMES, ascii_uppercase, LAST_NAMES)
        ]
        rng.shuffle(self.person_names)
        self.landlords = self._investors(rng, LANDLORD, cfg.n_landlords, 0.5, llc_names)
        self.flippers = self._investors(rng, FLIPPER, cfg.n_flippers, 0.7, llc_names)
        self.activity = {o.id: rng.lognormvariate(0, 0.8) for o in self.landlords + self.flippers}

        self.agents: list[Ref] = []
        self.agents_by_hood: dict[str, list[Ref]] = {h: [] for h in hoods}
        second = _balanced(rng, hoods, cfg.n_agents)
        for i in range(cfg.n_agents):
            agent = Ref(f"agent-{i:03d}", f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}, Agent {i + 1}")
            self.agents.append(agent)
            for hood in {hoods[i % len(hoods)], second[i]}:
                self.agents_by_hood[hood].append(agent)

    def owner_id(self, strategy: str, index: int) -> str:
        digest = hashlib.sha256(f"{self.cfg.seed}:{strategy}:{index}".encode()).hexdigest()
        return f"owner-{digest[:10]}"

    def occupant(self, index: int) -> Ref:
        """Occupants are created as needed: each buys exactly once."""
        name = self.person_names[index % len(self.person_names)]
        if index >= len(self.person_names):
            name = f"{name} {index // len(self.person_names) + 1}"
        owner = Ref(self.owner_id(OCCUPANT, index), name, "person")
        self.strategy[owner.id] = OCCUPANT
        return owner

    def _investors(self, rng: Random, strategy: str, n: int, llc_share: float, llc_names: list[str]) -> list[Ref]:
        hoods = tuple(NEIGHBORHOODS)
        investors = []
        for i, first_home in enumerate(_balanced(rng, hoods, n)):
            owner_id = self.owner_id(strategy, i)
            if llc_names and rng.random() < llc_share:
                owner = Ref(owner_id, llc_names.pop(), "llc")
            else:
                owner = Ref(owner_id, self.person_names.pop(), "person")
            others = rng.sample([h for h in hoods if h != first_home], rng.choice((1, 2)))
            self.strategy[owner_id] = strategy
            self.homes[owner_id] = (first_home, *others)
            investors.append(owner)

        unpaired = investors[:]
        rng.shuffle(unpaired)
        while len(unpaired) > 1:
            a = unpaired.pop()
            local = [o for o in unpaired if set(self.homes[o.id]) & set(self.homes[a.id])]
            b = rng.choice(local or unpaired)
            unpaired.remove(b)
            self.partner[a.id], self.partner[b.id] = b, a
        return investors


# A step is (days until it happens, event fields); a process yields steps.
Step = tuple[float, dict]


class _Market:
    """Changing state for one pass over the event stream."""

    def __init__(self, world: World) -> None:
        self.world, self.cfg = world, world.cfg
        self.rng = Random(f"{world.cfg.seed}:behaviour")
        self.value = {p.ref.id: p.value for p in world.properties}
        self.owners: dict[str, tuple[Ref, ...]] = {}
        self.rent: dict[str, int] = {}
        self.busy: set[str] = set()  # listed, or bought and not yet settled
        self.occupants = 0

    def new_occupant(self) -> Ref:
        self.occupants += 1
        return self.world.occupant(self.occupants - 1)

    def strategy_of(self, property_id: str) -> str:
        return self.world.strategy[self.owners[property_id][0].id]

    def county_roll(self) -> Iterator[dict]:
        for prop in self.world.properties:
            local = [o for o in self.world.landlords if prop.neighborhood in self.world.homes[o.id]]
            if local and self.rng.random() < self.cfg.initial_landlord_share:
                owner = self.weighted(local)
            else:
                owner = self.new_occupant()
            self.owners[prop.ref.id] = (owner,)
            yield self.assessment(prop)

    def assessment(self, prop: Property) -> dict:
        return dict(
            event_type=TAX_ASSESSED,
            property_ref=prop.ref,
            neighborhood=self.world.neighborhoods[prop.neighborhood],
            schools=prop.schools,
            owners=self.owners[prop.ref.id],
            property_type=prop.property_type,
            amount=_round(self.value[prop.ref.id] * self.rng.uniform(0.88, 0.96)),
        )

    def weighted(self, investors: list[Ref]) -> Ref:
        return self.rng.choices(investors, weights=[self.world.activity[o.id] for o in investors])[0]

    def pick_buyers(self, prop: Property, price: int) -> tuple[Ref, ...]:
        world, rng = self.world, self.rng
        below = price < median_price(prop.neighborhood, prop.property_type)
        roll = rng.random()
        if below and roll < 0.45:
            pool = world.flippers
        elif roll < (0.70 if below else 0.25):
            pool = world.landlords
        else:
            return (self.new_occupant(),)

        sellers = {o.id for o in self.owners[prop.ref.id]}
        pool = [o for o in pool if o.id not in sellers]
        if rng.random() < self.cfg.home_affinity:
            pool = [o for o in pool if prop.neighborhood in world.homes[o.id]] or pool
        buyer = self.weighted(pool)
        partner = world.partner.get(buyer.id)
        if partner and partner.id not in sellers and rng.random() < self.cfg.co_invest_rate:
            return (buyer, partner)
        return (buyer,)

    def find(self, wanted) -> Property | None:
        for _ in range(30):
            prop = self.rng.choice(self.world.properties)
            if prop.ref.id not in self.busy and wanted(prop.ref.id):
                return prop
        return None

    # --- processes ---

    def sale(self, prop: Property, asking: int, delay: float = 0) -> Iterator[Step]:
        """Listing through closing, then whatever the buyer does with it."""
        rng, pid = self.rng, prop.ref.id
        self.busy.add(pid)
        hood = prop.neighborhood
        agent = rng.choice(self.world.agents_by_hood[hood])
        base = dict(property_ref=prop.ref)
        final = _round(asking * rng.uniform(0.93, 0.98)) if rng.random() < 0.3 else asking
        price = _round(final * rng.uniform(0.97, 1.0))

        yield delay, dict(
            base, event_type=LISTING_CREATED, agent=agent, amount=asking, property_type=prop.property_type,
            neighborhood=self.world.neighborhoods[hood], schools=prop.schools,
        )
        if final != asking:
            yield rng.uniform(5, 20), dict(base, event_type=PRICE_CHANGED, amount=final)
        yield rng.uniform(7, 30), dict(base, event_type=STATUS_CHANGED, status="pending")
        if rng.random() < 0.05:  # the deal falls through, then a new one is agreed
            yield rng.uniform(3, 14), dict(base, event_type=STATUS_CHANGED, status="active")
            yield rng.uniform(7, 30), dict(base, event_type=STATUS_CHANGED, status="pending")
        buyers = self.pick_buyers(prop, price)
        yield rng.uniform(15, 40), dict(base, event_type=STATUS_CHANGED, status="sold", owners=buyers, amount=price)

        self.owners[pid] = buyers
        self.rent.pop(pid, None)
        strategy = self.strategy_of(pid)
        if strategy == LANDLORD:
            rent = _round(self.value[pid] * MONTHLY_RENT_RATIO, 25)
            yield rng.uniform(5, 30), dict(base, event_type=RENT_LISTED, amount=rent)
            self.rent[pid] = rent
        elif strategy == FLIPPER:
            yield rng.uniform(3, 15), dict(base, event_type=PERMIT_FILED, permit_type=rng.choice(PERMITS))
            relist = _round(price * rng.uniform(1.18, 1.35))
            self.value[pid] = relist
            yield from self.sale(prop, relist, delay=rng.uniform(45, 150))
        self.busy.discard(pid)

    def something_new(self) -> Iterator[Step]:
        rng = self.rng
        roll = rng.random()
        if roll < 0.55:
            # Landlords rarely sell.
            prop = self.find(lambda pid: self.strategy_of(pid) != LANDLORD or rng.random() < 0.15)
            if prop:
                yield from self.sale(prop, _round(self.value[prop.ref.id] * rng.uniform(0.98, 1.06)))
                return
        elif roll < 0.75:
            prop = self.find(lambda pid: self.strategy_of(pid) == LANDLORD)
            if prop:
                pid = prop.ref.id
                if pid in self.rent:
                    kind, rent = RENT_CHANGED, _round(self.rent[pid] * rng.uniform(0.97, 1.08), 25)
                else:
                    kind, rent = RENT_LISTED, _round(self.value[pid] * MONTHLY_RENT_RATIO, 25)
                self.rent[pid] = rent
                yield 0, dict(event_type=kind, property_ref=prop.ref, amount=rent)
                return
        elif roll < 0.85:
            prop = self.find(lambda pid: True)
            if prop:
                yield 0, dict(event_type=PERMIT_FILED, property_ref=prop.ref, permit_type=rng.choice(PERMITS))
                return
        yield 0, self.assessment(rng.choice(self.world.properties))


class Simulator:
    def __init__(self, cfg: SimConfig = SimConfig()) -> None:
        self.cfg = cfg
        self.world = World(cfg)

    def deliveries(self) -> Iterator[Delivery]:
        """Endless stream as a consumer sees it, with duplicates and late events."""
        cfg = self.cfg
        # Own random stream, so changing fault rates never changes the graph.
        rng = Random(f"{cfg.seed}:faults")
        # Copies per original that makes copies `duplicate_rate` of the total.
        copy_probability = cfg.duplicate_rate / (1 - cfg.duplicate_rate)
        tiebreak = count()
        pending: list[tuple[datetime, int, Delivery]] = []

        def schedule(due: datetime, delivery: Delivery) -> None:
            heapq.heappush(pending, (due, next(tiebreak), delivery))

        def maybe_copy(delivery: Delivery, now: datetime) -> None:
            if rng.random() < copy_probability:
                delay = timedelta(seconds=rng.uniform(0, cfg.duplicate_max_s))
                schedule(now + delay, Delivery(delivery.event, True, delivery.is_late))

        for event in self.events():
            if rng.random() < cfg.late_rate:
                delay = timedelta(seconds=rng.uniform(cfg.late_min_s, cfg.late_max_s))
                schedule(event.event_time + delay, Delivery(event, False, True))
                continue
            now = event.event_time  # newest event_time delivered so far
            delivery = Delivery(event, False, False)
            yield delivery
            maybe_copy(delivery, now)
            while pending and pending[0][0] <= now:
                delivery = heapq.heappop(pending)[2]
                yield delivery
                if not delivery.is_duplicate:
                    maybe_copy(delivery, now)

    def events(self) -> Iterator[Event]:
        """Endless stream of true events: unique and in event_time order."""
        cfg = self.cfg
        market = _Market(self.world)
        clock_rng = Random(f"{cfg.seed}:clock")
        clock = cfg.start_time
        number = count(1)

        def emit(data: dict, mean_gap_s: float) -> Event:
            nonlocal clock
            clock += timedelta(seconds=clock_rng.uniform(0, 2 * mean_gap_s))
            return Event(event_id=f"{data['event_type']}-{cfg.seed}-{next(number):08d}", event_time=clock, **data)

        for data in market.county_roll():
            yield emit(data, cfg.catalog_gap_s)

        scheduled: list[tuple[datetime, int, dict, Iterator[Step]]] = []
        order = count()
        while True:
            if scheduled and scheduled[0][0] <= clock:
                _, _, data, process = heapq.heappop(scheduled)
            else:
                process = market.something_new()
                _, data = next(process)
            yield emit(data, cfg.mean_gap_s)
            # Resuming the process applies this step's effect on the market.
            step = next(process, None)
            if step is not None:
                days, following = step
                heapq.heappush(scheduled, (clock + timedelta(days=days), next(order), following, process))
