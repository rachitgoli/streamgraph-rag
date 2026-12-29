from datetime import datetime, timezone

from src.schema import Event, Ref


def test_event_is_frozen_and_keeps_dedup_key():
    event = Event(
        event_id="evt-1",
        event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        event_type="rent_listed",
        property_ref=Ref("prop-1", "100 Alder Ct"),
        amount=2400,
    )
    assert event.event_id == "evt-1"
    try:
        event.event_id = "evt-2"  # type: ignore[misc]
        raise AssertionError("Event should be frozen")
    except AttributeError:
        pass


def test_json_round_trip_keeps_nested_references():
    event = Event(
        event_id="evt-2",
        event_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        event_type="tax_assessed",
        property_ref=Ref("prop-1", "100 Alder Ct"),
        neighborhood=Ref("hood-reston", "Reston"),
        schools=(Ref("school-1", "Willow Elementary"),),
        owners=(Ref("owner-1", "Potomac Homes LLC", "llc"),),
        amount=400_000,
    )
    assert Event.from_json(event.to_json()) == event
