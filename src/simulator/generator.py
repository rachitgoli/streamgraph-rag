"""Synthetic e-commerce event stream with learnable graph structure.

Generative process
==================

1. World (fixed for a given seed and config)
   - There are 5 latent interest clusters. Each one prefers 2 of the 10
     product categories, and no category is shared between clusters.
   - Each user belongs to one cluster and has a log-normal activity weight,
     so a few users are much busier than the rest.
   - Each brand specialises in one category. Each product belongs to one
     category, is made by a brand from that category, and has a Zipf-like
     popularity weight within it.
   - Clusters and categories are never emitted, and IDs do not encode them.
     Product names do hint at the category ("... Espresso Machine"), as real
     names would, so a model given name embeddings starts with that signal.

2. Interactions (an endless sequence of true events)
   - Catalog first: one `product MADE_BY brand` event per product.
   - Then each step is a follow, a review or a purchase:
     * BOUGHT: pick a user by activity. With probability `purchase_affinity`
       pick one of their cluster's preferred categories, otherwise one of the
       other 8. Then pick a product in that category by popularity. Repeat
       purchases are allowed.
     * REVIEWED: pick a (user, product) pair that was bought but not yet
       reviewed, so reviews inherit the purchase structure.
     * FOLLOWS: pick a user by activity. With probability `follow_affinity`
       the target is in the same cluster, otherwise in another. Each
       (follower, followee) pair occurs once.
   - An order or review is an edge, not a node. Its event_id
     ("order-...", "review-...") identifies it and is what answers cite.

3. Time
   - Event time is a simulated clock starting at `start_time`, advancing by
     Uniform(0, 2 * mean_gap_s) per event. It never reads the wall clock, so
     output does not depend on when, or how fast, the simulator runs.

4. Delivery faults (applied on top; the true events do not change)
   - Late: a `late_rate` share of events is held back until the newest
     delivered event_time is at least Uniform(late_min_s, late_max_s) ahead.
     Because delivery is delayed and event_time is not edited, a review never
     has an earlier event_time than its purchase.
   - Duplicate: identical copies, same event_id, redelivered within a couple
     of simulated minutes. `duplicate_rate` is the share of all deliveries
     that are copies.
   - A processor watermark between `max_on_time_lag_s` and `late_min_s`
     separates late from on-time deliveries exactly.

Why it is learnable: users in a cluster buy from the same small product pool
and follow each other, so held-out edges are predictable from shared
neighbours. With purchase_affinity = 0.2 (2 of 10 categories), purchases carry
no cluster signal; the tests use that as a negative control.

Replays: the same seed and config give the same event_ids, so running twice
into one database is a no-op after dedup. Event and entity IDs are reused when
only the config changes, and entity IDs are also reused across seeds, so reset
the database before switching either.
"""
from __future__ import annotations

import heapq
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import accumulate, count, product as cartesian
from random import Random

from src.schema import Event

BOUGHT = "BOUGHT"
MADE_BY = "MADE_BY"
REVIEWED = "REVIEWED"
FOLLOWS = "FOLLOWS"

# Index = cluster. Each cluster prefers exactly these categories.
CLUSTER_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("running", "camping"),
    ("kitchen", "coffee"),
    ("gaming", "audio"),
    ("gardening", "decor"),
    ("baby", "toys"),
)
CATEGORIES = tuple(c for pair in CLUSTER_CATEGORIES for c in pair)

CATEGORY_ITEMS: dict[str, tuple[str, ...]] = {
    "running": ("Running Shoes", "Running Shorts", "Hydration Vest", "Race Socks", "GPS Watch"),
    "camping": ("Tent", "Sleeping Bag", "Camp Stove", "Headlamp", "Hiking Backpack"),
    "kitchen": ("Chef Knife", "Skillet", "Dutch Oven", "Cutting Board", "Stand Mixer"),
    "coffee": ("Burr Grinder", "Espresso Machine", "Gooseneck Kettle", "French Press", "Milk Frother"),
    "gaming": ("Gaming Mouse", "Mechanical Keyboard", "Game Controller", "Gaming Chair", "Gaming Monitor"),
    "audio": ("Headphones", "Bookshelf Speakers", "Turntable", "Soundbar", "USB Microphone"),
    "gardening": ("Pruning Shears", "Raised Bed", "Watering Can", "Garden Hose", "Compost Bin"),
    "decor": ("Table Lamp", "Area Rug", "Wall Mirror", "Throw Pillow", "Picture Frame"),
    "baby": ("Stroller", "Baby Monitor", "High Chair", "Diaper Bag", "Crib"),
    "toys": ("Building Blocks", "Train Set", "Plush Bear", "Puzzle", "Dollhouse"),
}
ADJECTIVES = ("Classic", "Compact", "Deluxe", "Essential", "Premium", "Pro", "Signature", "Ultra")
BRAND_STEMS = ("Alder", "Birch", "Cobalt", "Delta", "Ember", "Fjord", "Granite", "Harbor", "Indigo", "Juniper")
BRAND_SUFFIXES = ("Works", "Supply", "Goods", "Labs")
FIRST_NAMES = (
    "Ada", "Ben", "Chloe", "Dev", "Elena", "Farid", "Grace", "Hugo", "Iris", "Jonas",
    "Kavya", "Liam", "Mei", "Noah", "Olga", "Priya", "Quinn", "Rosa", "Sam", "Tara",
    "Umar", "Vera", "Wes", "Yuki", "Zane",
)
LAST_NAMES = (
    "Abbott", "Banerjee", "Castro", "Dubois", "Evans", "Fischer", "Garcia", "Huang", "Ivanov", "Jensen",
    "Kapoor", "Lopez", "Moreau", "Nakamura", "Okafor", "Patel", "Quigley", "Rossi", "Silva", "Tanaka",
)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 42
    n_users: int = 500
    n_products: int = 200
    n_brands: int = 20
    purchase_affinity: float = 0.85  # P(purchase falls in the cluster's categories)
    follow_affinity: float = 0.80    # P(followee is in the follower's cluster)
    follow_share: float = 0.25       # interaction mix; the rest are purchases
    review_share: float = 0.20
    duplicate_rate: float = 0.05
    late_rate: float = 0.02
    mean_gap_s: float = 30.0
    duplicate_max_s: float = 120.0
    late_min_s: float = 600.0
    late_max_s: float = 3600.0
    start_time: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)

    @property
    def max_on_time_lag_s(self) -> float:
        """Largest possible lag of a delivery that is not late."""
        return self.duplicate_max_s + 2 * self.mean_gap_s

    def __post_init__(self) -> None:
        for name in ("purchase_affinity", "follow_affinity", "follow_share", "review_share", "late_rate"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not 0 <= self.duplicate_rate <= 0.5:
            raise ValueError("duplicate_rate must be between 0 and 0.5")
        if self.late_rate == 1:
            raise ValueError("late_rate must be below 1: lateness is relative to on-time events")
        if self.follow_share + self.review_share >= 1:
            raise ValueError("follow_share + review_share must leave room for purchases")
        if self.n_users < 2 * len(CLUSTER_CATEGORIES):
            raise ValueError("need at least 2 users per cluster")
        if min(self.n_products, self.n_brands) < len(CATEGORIES):
            raise ValueError("need at least one product and one brand per category")
        if self.mean_gap_s <= 0 or self.duplicate_max_s < 0:
            raise ValueError("mean_gap_s must be positive and duplicate_max_s non-negative")
        if not self.max_on_time_lag_s < self.late_min_s <= self.late_max_s:
            raise ValueError("need max_on_time_lag_s < late_min_s <= late_max_s")


@dataclass(frozen=True)
class Entity:
    id: str
    type: str
    name: str


@dataclass(frozen=True)
class Delivery:
    """An event as it arrives. The flags are ground truth and never sent."""
    event: Event
    is_duplicate: bool
    is_late: bool


def _names(rng: Random, parts: list[tuple[str, ...]], n: int) -> list[str]:
    """n distinct names from the shuffled product of parts, numbered on overflow."""
    base = [" ".join(p) for p in cartesian(*parts)]
    rng.shuffle(base)
    return [
        base[i % len(base)] + (f" {i // len(base) + 1}" if i >= len(base) else "")
        for i in range(n)
    ]


def _balanced(rng: Random, labels: range | tuple[str, ...], n: int) -> list:
    """n labels in near-equal counts, in random order so IDs leak nothing."""
    out = [labels[i % len(labels)] for i in range(n)]
    rng.shuffle(out)
    return out


class World:
    """Entities plus the latent labels behind them (for tests and evals only)."""

    def __init__(self, cfg: SimConfig) -> None:
        rng = Random(f"{cfg.seed}:world")

        self.users = [
            Entity(f"user-{i:04d}", "user", name)
            for i, name in enumerate(_names(rng, [FIRST_NAMES, LAST_NAMES], cfg.n_users))
        ]
        clusters = _balanced(rng, range(len(CLUSTER_CATEGORIES)), cfg.n_users)
        self.user_cluster: dict[str, int] = {u.id: c for u, c in zip(self.users, clusters)}
        self.cluster_users: list[list[Entity]] = [[] for _ in CLUSTER_CATEGORIES]
        for user in self.users:
            self.cluster_users[self.user_cluster[user.id]].append(user)
        self.user_cum_weights = list(accumulate(rng.lognormvariate(0, 0.8) for _ in self.users))

        self.brands = [
            Entity(f"brand-{i:03d}", "brand", name)
            for i, name in enumerate(_names(rng, [BRAND_STEMS, BRAND_SUFFIXES], cfg.n_brands))
        ]
        brand_categories = _balanced(rng, CATEGORIES, cfg.n_brands)

        self.products: list[Entity] = []
        self.product_category: dict[str, str] = {}
        self.product_brand: dict[str, Entity] = {}
        self.category_products: dict[str, list[Entity]] = {c: [] for c in CATEGORIES}
        product_categories = _balanced(rng, CATEGORIES, cfg.n_products)
        name_pools = {}
        for category in CATEGORIES:
            makers = {b.name: b for b, c in zip(self.brands, brand_categories) if c == category}
            names = _names(
                rng,
                [tuple(makers), ADJECTIVES, CATEGORY_ITEMS[category]],
                product_categories.count(category),
            )
            name_pools[category] = (makers, iter(names))
        for i, category in enumerate(product_categories):
            makers, names = name_pools[category]
            name = next(names)
            item = Entity(f"product-{i:04d}", "product", name)
            self.products.append(item)
            self.product_category[item.id] = category
            self.product_brand[item.id] = next(
                b for brand_name, b in makers.items() if name.startswith(brand_name + " ")
            )
            self.category_products[category].append(item)
        self.category_cum_weights = {
            c: list(accumulate((rank + 1) ** -0.8 for rank in range(len(items))))
            for c, items in self.category_products.items()
        }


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
        rng = Random(f"{cfg.seed}:clock")
        clock = cfg.start_time
        for n, (kind, entity, relation, target) in enumerate(self._interactions(), start=1):
            clock += timedelta(seconds=rng.uniform(0, 2 * cfg.mean_gap_s))
            yield Event(
                event_id=f"{kind}-{cfg.seed}-{n:08d}",
                event_time=clock,
                entity_id=entity.id,
                entity_type=entity.type,
                entity_name=entity.name,
                relation=relation,
                target_id=target.id,
                target_type=target.type,
                target_name=target.name,
            )

    def _interactions(self) -> Iterator[tuple[str, Entity, str, Entity]]:
        cfg, world = self.cfg, self.world
        rng = Random(f"{cfg.seed}:behaviour")

        for item in world.products:
            yield "product", item, MADE_BY, world.product_brand[item.id]

        followed: set[tuple[str, str]] = set()
        bought: set[tuple[str, str]] = set()
        unreviewed: list[tuple[Entity, Entity]] = []
        while True:
            roll = rng.random()
            if roll < cfg.follow_share:
                pair = self._pick_follow(rng, followed)
                if pair:
                    followed.add((pair[0].id, pair[1].id))
                    yield "follow", pair[0], FOLLOWS, pair[1]
                    continue
            elif roll < cfg.follow_share + cfg.review_share and unreviewed:
                i = rng.randrange(len(unreviewed))
                unreviewed[i], unreviewed[-1] = unreviewed[-1], unreviewed[i]
                user, item = unreviewed.pop()
                yield "review", user, REVIEWED, item
                continue
            # Purchase, or the fallback when no follow or review is possible.
            user, item = self._pick_purchase(rng)
            if (user.id, item.id) not in bought:
                bought.add((user.id, item.id))
                unreviewed.append((user, item))
            yield "order", user, BOUGHT, item

    def _pick_user(self, rng: Random) -> Entity:
        return rng.choices(self.world.users, cum_weights=self.world.user_cum_weights)[0]

    def _pick_purchase(self, rng: Random) -> tuple[Entity, Entity]:
        world = self.world
        user = self._pick_user(rng)
        preferred = CLUSTER_CATEGORIES[world.user_cluster[user.id]]
        if rng.random() < self.cfg.purchase_affinity:
            category = rng.choice(preferred)
        else:
            category = rng.choice([c for c in CATEGORIES if c not in preferred])
        item = rng.choices(
            world.category_products[category],
            cum_weights=world.category_cum_weights[category],
        )[0]
        return user, item

    def _pick_follow(self, rng: Random, followed: set[tuple[str, str]]) -> tuple[Entity, Entity] | None:
        world = self.world
        for _ in range(10):  # give up when a busy user already follows most candidates
            user = self._pick_user(rng)
            cluster = world.user_cluster[user.id]
            if rng.random() >= self.cfg.follow_affinity:
                cluster = rng.choice([c for c in range(len(CLUSTER_CATEGORIES)) if c != cluster])
            target = rng.choice(world.cluster_users[cluster])
            if target.id != user.id and (user.id, target.id) not in followed:
                return user, target
        return None
