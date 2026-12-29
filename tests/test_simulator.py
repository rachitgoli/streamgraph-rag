"""Simulator properties: determinism, fault rates, and learnable structure.

Docker is not required. Runs are seeded, so the statistical checks give the
same result every time.
"""
from __future__ import annotations

import os
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import timedelta
from itertools import islice
from pathlib import Path
from statistics import median

import pytest

from src.processor.mappings import validate
from src.schema import EVENT_TYPES, STATUSES, Event
from src.simulator.generator import (
    FLIPPER, LANDLORD, NEIGHBORHOODS, OCCUPANT, SimConfig, Simulator, median_price,
)
from src.simulator.main import pace

ROOT = Path(__file__).resolve().parents[1]
N = 20_000


def deliveries(n=N, **config):
    return list(islice(Simulator(SimConfig(**config)).deliveries(), n))


def true_events(n=N, **config):
    sim = Simulator(SimConfig(**config))
    return list(islice(sim.events(), n)), sim.world


@pytest.fixture(scope="module")
def stream():
    return deliveries()


@pytest.fixture(scope="module")
def history():
    return true_events()


def is_sale(e):
    return e.event_type == "status_changed" and e.status == "sold"


# --- determinism ---

def test_same_seed_gives_identical_stream(stream):
    assert deliveries() == stream


def test_different_seeds_differ():
    a, _ = true_events(2000, seed=1)
    b, _ = true_events(2000, seed=2)
    assert not {e.event_id for e in a} & {e.event_id for e in b}
    assert [e.property_ref for e in a] != [e.property_ref for e in b]


def test_identical_output_across_processes():
    """Catches dependence on set order or hash(), which vary with PYTHONHASHSEED."""
    def run(hash_seed):
        return subprocess.run(
            [sys.executable, "-m", "src.simulator.main", "--dry-run", "--rate", "0", "--count", "3000"],
            cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True, text=True, check=True,
        ).stdout
    first = run("1")
    assert len(first.splitlines()) == 3000
    assert first == run("2")


def test_fault_rates_do_not_change_the_true_events(history):
    assert true_events(duplicate_rate=0.3, late_rate=0.3)[0] == history[0]


# --- duplicates and late events ---

def test_duplicate_rate_and_identical_copies(stream):
    seen = {}
    repeats = 0
    for d in stream:
        repeat = d.event.event_id in seen
        assert repeat == d.is_duplicate
        if repeat:
            assert d.event == seen[d.event.event_id]
            repeats += 1
        seen[d.event.event_id] = d.event
    assert repeats / len(stream) == pytest.approx(0.05, abs=0.005)


def test_late_rate_measured_the_way_a_processor_would(stream):
    """Dedup first, then a watermark on event_time. No peeking at the flag."""
    allowed = timedelta(minutes=5)
    applied = set()
    newest = stream[0].event.event_time
    late = 0
    for d in stream:
        if d.event.event_id in applied:
            continue
        is_late = newest - d.event.event_time > allowed
        assert is_late == d.is_late
        late += is_late
        if not is_late:
            applied.add(d.event.event_id)
            newest = max(newest, d.event.event_time)
    assert late / len(stream) == pytest.approx(0.02, abs=0.004)


def test_faults_can_be_switched_off(history):
    assert [d.event for d in deliveries(duplicate_rate=0, late_rate=0)] == history[0]


# --- the stream is well formed ---

def test_every_event_is_valid_and_round_trips(history):
    events, _ = history
    assert {e.event_type for e in events} == set(EVENT_TYPES)
    assert {e.status for e in events if e.status} == set(STATUSES)
    for e in events:
        validate(e)
    for e in events[:2000]:
        assert Event.from_json(e.to_json()) == e


def test_events_are_causally_consistent(history):
    events, world = history
    owners, listing, status, previous = {}, {}, {}, None
    for i, e in enumerate(events):
        assert previous is None or e.event_time >= previous
        previous = e.event_time
        pid = e.property_ref.id
        if i < len(world.properties):
            assert e.event_type == "tax_assessed" and pid not in owners
            owners[pid] = e.owners
        elif e.event_type == "tax_assessed":
            assert e.owners == owners[pid]
        elif e.event_type == "listing_created":
            assert pid not in listing
            listing[pid], status[pid] = e.amount, "active"
        elif e.event_type == "price_changed":
            assert status[pid] == "active" and e.amount < listing[pid]
            listing[pid] = e.amount
        elif e.event_type == "status_changed":
            assert pid in listing and e.status != status[pid]
            status[pid] = e.status
            if e.status == "sold":
                assert e.amount <= listing.pop(pid)
                assert not {o.id for o in e.owners} & {o.id for o in owners[pid]}
                owners[pid] = e.owners
        elif e.event_type in ("rent_listed", "rent_changed"):
            assert world.strategy[owners[pid][0].id] == LANDLORD


def test_names_and_ids_are_unique(history):
    events, world = history
    assert len({p.ref.name for p in world.properties}) == len(world.properties)
    owners = {o.id: o.name for e in events for o in e.owners}
    assert len(set(owners.values())) == len(owners)


def test_prices_differ_by_neighborhood(history):
    events, world = history
    ratio = defaultdict(list)
    for e in events[:len(world.properties)]:  # county roll: one assessment each
        ratio[e.neighborhood.name].append(e.amount)
    typical = {hood: median(amounts) for hood, amounts in ratio.items()}
    assert set(typical) == set(NEIGHBORHOODS)
    assert typical["Fairfax"] > 1.2 * typical["Centreville"]
    # Within a neighborhood and type, market values centre on its median.
    for hood in NEIGHBORHOODS:
        values = [p.value / median_price(hood, p.property_type) for p in world.properties if p.neighborhood == hood]
        assert median(values) == pytest.approx(1.0, abs=0.08)


# --- owner strategies ---

def sales_by(events, world, strategy):
    return [(e, o) for e in events if is_sale(e) for o in e.owners if world.strategy[o.id] == strategy]


def home_lift(events, world):
    """Landlord and flipper purchases per home area over purchases per other area."""
    home_rate, other_rate, count = 0.0, 0.0, 0
    for strategy in (LANDLORD, FLIPPER):
        for e, owner in sales_by(events, world, strategy):
            homes = world.homes[owner.id]
            if world.property_by_id[e.property_ref.id].neighborhood in homes:
                home_rate += 1 / len(homes)
            else:
                other_rate += 1 / (len(NEIGHBORHOODS) - len(homes))
            count += 1
    assert count > 500
    return home_rate / other_rate


def test_investors_buy_in_their_home_neighborhoods(history):
    # Partners tag along outside their own areas, so this is below the pure 0.9.
    assert home_lift(*history) > 10


def test_no_home_affinity_means_no_neighborhood_signal():
    """Negative control: the lift comes from affinity, not from the setup."""
    assert home_lift(*true_events(home_affinity=0, co_invest_rate=0)) == pytest.approx(1.0, abs=0.2)


def test_next_purchase_follows_existing_holdings(history):
    """The link-prediction signal, using only the past: investors mostly buy
    where they have bought or held property before."""
    events, world = history
    held: dict[str, set[str]] = defaultdict(set)
    hits = total = 0
    for e in events:
        if not e.owners:
            continue
        hood = world.property_by_id[e.property_ref.id].neighborhood
        for owner in e.owners:
            if is_sale(e) and world.strategy[owner.id] != OCCUPANT and held[owner.id]:
                hits += hood in held[owner.id]
                total += 1
            held[owner.id].add(hood)
    # Picking a neighborhood at random would match the 2-3 held ones ~30% of the time.
    assert total > 500 and hits / total > 0.75


def test_landlords_accumulate_rentals_in_two_or_three_neighborhoods(history):
    events, world = history
    current = {}
    for e in events:
        if e.owners:
            current[e.property_ref.id] = e.owners
    holdings = defaultdict(list)
    for pid, owners in current.items():
        for o in owners:
            if world.strategy[o.id] == LANDLORD:
                holdings[o.id].append(world.property_by_id[pid].neighborhood)
    assert all(2 <= len(world.homes[o.id]) <= 3 for o in world.landlords)
    assert median(len(h) for h in holdings.values()) >= 5
    inside = sum(hood in world.homes[o] for o, hoods in holdings.items() for hood in hoods)
    assert inside / sum(len(h) for h in holdings.values()) > 0.8


def test_flippers_buy_below_median_and_relist_higher_within_months(history):
    events, world = history
    bought = {}  # property -> flip in progress
    relisted = []
    for e in events:
        pid = e.property_ref.id
        if is_sale(e) and world.strategy[e.owners[0].id] == FLIPPER:
            prop = world.property_by_id[pid]
            assert e.amount < median_price(prop.neighborhood, prop.property_type)
            bought[pid] = [e, False]
        elif pid in bought and e.event_type == "permit_filed":
            bought[pid][1] = True
        elif pid in bought and e.event_type == "listing_created":
            purchase, permitted = bought.pop(pid)
            assert permitted and e.amount > purchase.amount
            relisted.append((e.event_time - purchase.event_time).days)
    assert len(relisted) > 300
    assert 45 <= min(relisted) and max(relisted) <= 180


def test_owner_occupants_buy_once(history):
    events, world = history
    purchases = Counter(o.id for _, o in sales_by(events, world, OCCUPANT))
    assert purchases and max(purchases.values()) == 1
    initial = {o.id for e in events[:len(world.properties)] for o in e.owners if world.strategy[o.id] == OCCUPANT}
    assert not initial & set(purchases)


def test_co_investments_are_between_regular_partners(history):
    events, world = history
    joint = [e for e in events if is_sale(e) and len(e.owners) == 2]
    assert len(joint) > 50
    for e in joint:
        first, second = e.owners
        assert world.partner[first.id] == second
        assert world.strategy[first.id] == world.strategy[second.id] != OCCUPANT


def test_latent_strategy_is_never_emitted(history):
    events, _ = history
    wire = "".join(e.to_json() for e in events[:3000]).lower()
    assert not any(word in wire for word in (LANDLORD, FLIPPER, OCCUPANT, "strategy"))


# --- pacing and config ---

def test_pace_hits_the_requested_rate():
    now = [0.0]

    def sleep(seconds):
        now[0] += seconds

    times = [now[0] for _ in pace(range(101), rate=50, clock=lambda: now[0], sleep=sleep)]
    assert times[-1] == pytest.approx(2.0)


def test_pace_zero_never_sleeps():
    def sleep(_seconds):
        raise AssertionError("should not sleep")

    assert list(pace(range(5), rate=0, sleep=sleep)) == list(range(5))


@pytest.mark.parametrize("bad", [
    {"late_rate": 1.0},
    {"duplicate_rate": 0.9},
    {"home_affinity": 1.5},
    {"n_landlords": 3},
    {"n_properties": 2},
    {"late_min_s": 0},
])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        SimConfig(**bad)
