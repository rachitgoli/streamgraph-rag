"""Simulator properties: determinism, fault rates, and learnable structure.

Docker is not required. Runs are seeded, so the statistical checks give the
same result every time.
"""
from __future__ import annotations

import os
import subprocess
import sys
from collections import defaultdict
from datetime import timedelta
from itertools import combinations, islice
from pathlib import Path

import pytest

from src.schema import Event
from src.simulator.generator import (
    BOUGHT, CATEGORIES, CLUSTER_CATEGORIES, FOLLOWS, MADE_BY, REVIEWED, SimConfig, Simulator,
)
from src.simulator.main import pace

ROOT = Path(__file__).resolve().parents[1]
N = 20_000


def deliveries(n=N, **config):
    return list(islice(Simulator(SimConfig(**config)).deliveries(), n))


def true_events(n=N, **config):
    return list(islice(Simulator(SimConfig(**config)).events(), n))


@pytest.fixture(scope="module")
def stream():
    return deliveries()


@pytest.fixture(scope="module")
def events():
    return true_events()


# --- determinism ---

def test_same_seed_gives_identical_stream(stream):
    assert deliveries() == stream


def test_different_seeds_differ():
    a, b = true_events(1000, seed=1), true_events(1000, seed=2)
    assert not {e.event_id for e in a} & {e.event_id for e in b}
    assert [(e.entity_id, e.target_id) for e in a] != [(e.entity_id, e.target_id) for e in b]


def test_identical_output_across_processes():
    """Catches dependence on set order, which varies with PYTHONHASHSEED."""
    def run(hash_seed):
        return subprocess.run(
            [sys.executable, "-m", "src.simulator.main", "--dry-run", "--rate", "0", "--count", "2000"],
            cwd=ROOT, env={**os.environ, "PYTHONHASHSEED": hash_seed},
            capture_output=True, text=True, check=True,
        ).stdout
    first = run("1")
    assert len(first.splitlines()) == 2000
    assert first == run("2")


def test_fault_rates_do_not_change_the_true_events(events):
    assert true_events(duplicate_rate=0.3, late_rate=0.3) == events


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
    """Lateness comes from a watermark on event_time, not from the flag."""
    allowed = timedelta(minutes=5)
    newest = stream[0].event.event_time
    late = 0
    for d in stream:
        is_late = newest - d.event.event_time > allowed
        assert is_late == d.is_late
        late += is_late
        newest = max(newest, d.event.event_time)
    assert late / len(stream) == pytest.approx(0.02, abs=0.004)


def test_faults_can_be_switched_off(events):
    clean = deliveries(duplicate_rate=0, late_rate=0)
    assert [d.event for d in clean] == events


# --- domain rules ---

def test_relations_have_the_right_endpoint_types(events):
    expected = {
        BOUGHT: ("user", "product"),
        MADE_BY: ("product", "brand"),
        REVIEWED: ("user", "product"),
        FOLLOWS: ("user", "user"),
    }
    assert {e.relation for e in events} == set(expected)
    assert all((e.entity_type, e.target_type) == expected[e.relation] for e in events)


def test_events_are_causally_consistent(events):
    """Known products only, reviews after purchase, no self or repeat follows."""
    made, bought, reviewed, follows = set(), set(), set(), set()
    previous = SimConfig().start_time
    for e in events:
        assert e.event_time >= previous
        previous = e.event_time
        pair = (e.entity_id, e.target_id)
        if e.relation == MADE_BY:
            made.add(e.entity_id)
        elif e.relation == BOUGHT:
            assert e.target_id in made
            bought.add(pair)
        elif e.relation == REVIEWED:
            assert pair in bought and pair not in reviewed
            reviewed.add(pair)
        else:
            assert e.entity_id != e.target_id and pair not in follows
            follows.add(pair)


def test_entity_names_are_unique():
    world = Simulator().world
    names = [e.name for e in world.users + world.products + world.brands]
    assert len(names) == len(set(names))


def test_event_json_round_trip(events):
    for e in events[:500]:
        assert Event.from_json(e.to_json()) == e


# --- learnable structure ---

def purchase_lift(events, world):
    """Purchases per preferred category over purchases per other category."""
    inside = outside = 0
    for e in events:
        if e.relation == BOUGHT:
            preferred = CLUSTER_CATEGORIES[world.user_cluster[e.entity_id]]
            if world.product_category[e.target_id] in preferred:
                inside += 1
            else:
                outside += 1
    n_preferred = len(CLUSTER_CATEGORIES[0])
    return (inside / n_preferred) / (outside / (len(CATEGORIES) - n_preferred))


def test_same_cluster_purchase_rate_far_exceeds_cross_cluster(events):
    # Expected: (0.85 / 2) / (0.15 / 8), about 22.7
    assert purchase_lift(events, Simulator().world) > 15


def test_no_affinity_means_no_structure():
    """Negative control: at chance affinity the lift disappears."""
    cfg = {"purchase_affinity": 0.2}
    lift = purchase_lift(true_events(**cfg), Simulator(SimConfig(**cfg)).world)
    assert lift == pytest.approx(1.0, abs=0.15)


def test_structure_is_visible_from_edges_alone(events):
    """Same-cluster users share far more purchased products: the
    common-neighbours signal that link prediction relies on."""
    cluster = Simulator().world.user_cluster
    baskets = defaultdict(set)
    for e in events:
        if e.relation == BOUGHT:
            baskets[e.entity_id].add(e.target_id)
    shared = {True: [0, 0], False: [0, 0]}
    for a, b in combinations(baskets, 2):
        totals = shared[cluster[a] == cluster[b]]
        totals[0] += len(baskets[a] & baskets[b])
        totals[1] += 1
    same, cross = (total / pairs for total, pairs in (shared[True], shared[False]))
    assert same > 3 * cross


def test_follows_are_mostly_within_cluster(events):
    cluster = Simulator().world.user_cluster
    same = [cluster[e.entity_id] == cluster[e.target_id] for e in events if e.relation == FOLLOWS]
    assert sum(same) / len(same) == pytest.approx(0.80, abs=0.03)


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
    {"purchase_affinity": 1.5},
    {"n_brands": 3},
    {"late_min_s": 60.0},
])
def test_invalid_config_is_rejected(bad):
    with pytest.raises(ValueError):
        SimConfig(**bad)
