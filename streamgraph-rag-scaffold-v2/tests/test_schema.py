from datetime import datetime, timezone

from src.schema import Event


def test_event_is_frozen_and_keeps_dedup_key():
    event = Event(
        event_id="evt-1",
        event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        entity_id="user-1",
        entity_type="user",
        entity_name="Ada",
        relation="purchased",
        target_id="prod-1",
        target_type="product",
        target_name="Widget",
    )
    assert event.event_id == "evt-1"
    try:
        event.event_id = "evt-2"  # type: ignore[misc]
        raise AssertionError("Event should be frozen")
    except AttributeError:
        pass
