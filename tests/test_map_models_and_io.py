"""Unit tests for core.models, core.map_io, and config/default_map.json."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core import (
    DEFAULT_CHAIR_RADIUS,
    INFLATION_RADIUS,
    MAX_SERVICE_DISTANCE,
    MIN_ENTRANCE_SIZE,
    PARKING_SLOT_SPACING,
    ROBOT_RADIUS,
    Chair,
    Entrance,
    KitchenZone,
    MapFormatError,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
    build_table_preset,
    compute_parking_slots,
    create_default_map,
    create_perimeter_walls,
    load_map,
    map_from_dict,
    map_to_dict,
    save_map,
    validate_map,
)


def test_point2d_is_frozen_and_computes_distance() -> None:
    p1 = Point2D(1.0, 2.0)
    p2 = Point2D(4.0, 6.0)
    assert p1.distance_to(p2) == pytest.approx(5.0)
    with pytest.raises(AttributeError):
        p1.x = 3.0  # type: ignore[misc]


def test_wall_invariants_and_contains_point() -> None:
    with pytest.raises(ValueError):
        Wall(0.0, 0.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        Wall(0.0, 0.0, 1.0, -0.5)

    wall = Wall(1.0, 2.0, 3.0, 4.0)
    assert wall.bounds == (1.0, 2.0, 4.0, 6.0)
    assert wall.contains_point(1.0, 2.0)
    assert wall.contains_point(4.0, 6.0)
    assert not wall.contains_point(0.8, 2.0)
    assert wall.contains_point(0.8, 2.0, pad=0.3)


def test_chair_invariants_and_contains_point() -> None:
    with pytest.raises(ValueError):
        Chair(1.0, 1.0, 0.0)
    chair = Chair(2.0, 3.0, 0.2)
    assert chair.contains_point(2.1, 3.1)
    assert not chair.contains_point(2.4, 3.0)
    assert chair.contains_point(2.4, 3.0, pad=0.3)


def test_table_invariants_bounds_and_move_by() -> None:
    with pytest.raises(ValueError):
        Table(0, 5.0, 5.0, 1.2, 1.2, [], Point2D(4.0, 5.0))
    with pytest.raises(ValueError):
        Table(1, 5.0, 5.0, 0.0, 1.2, [], Point2D(4.0, 5.0))

    table = build_table_preset(1, 8.0, 10.5)
    assert table.bounds == pytest.approx((7.4, 9.9, 8.6, 11.1))
    assert table.contains_point(8.0, 10.5)
    assert not table.contains_point(7.2, 10.5)
    assert table.contains_point(7.2, 10.5, pad=0.3)

    table.move_by(1.5, -2.0)
    assert (table.x, table.y) == pytest.approx((9.5, 8.5))
    assert table.chairs[0].x == pytest.approx(9.5)
    assert table.chairs[0].y == pytest.approx(9.3)
    assert table.chairs[1].y == pytest.approx(7.7)
    assert table.service_waypoint == Point2D(pytest.approx(8.5), pytest.approx(8.5))


def test_parking_zone_and_pickup_waypoint_invariants() -> None:
    with pytest.raises(ValueError):
        ParkingZone(0.0, 0.0, -1.0, 2.0)
    pz = ParkingZone(0.5, 10.0, 4.0, 3.2)
    assert pz.bounds == (0.5, 10.0, 4.5, 13.2)

    with pytest.raises(ValueError):
        PickupWaypoint("", 1.0, 1.0)
    with pytest.raises(ValueError):
        PickupWaypoint("   ", 1.0, 1.0)


def test_entrance_invariants_bounds_center_and_contains_point() -> None:
    assert MIN_ENTRANCE_SIZE == 0.60
    with pytest.raises(ValueError):
        Entrance("", 1.0, 0.2, 1.2, 0.8)
    with pytest.raises(ValueError):
        Entrance("   ", 1.0, 0.2, 1.2, 0.8)
    with pytest.raises(ValueError):
        Entrance("E1", 1.0, 0.2, 0.0, 0.8)
    with pytest.raises(ValueError):
        Entrance("E1", 1.0, 0.2, 1.2, -0.5)

    entrance = Entrance("E1", 9.0, 0.25, 1.5, 0.75)
    assert entrance.bounds == pytest.approx((9.0, 0.25, 10.5, 1.0))
    assert entrance.center == Point2D(pytest.approx(9.75), pytest.approx(0.625))
    assert entrance.contains_point(9.0, 0.25)
    assert entrance.contains_point(10.5, 1.0)
    assert not entrance.contains_point(8.8, 0.6)
    assert entrance.contains_point(8.8, 0.6, pad=0.25)


def test_restaurant_map_invariants_clone_and_next_ids() -> None:
    with pytest.raises(ValueError):
        RestaurantMap(width=0.0)
    with pytest.raises(ValueError):
        RestaurantMap(resolution=-0.1)

    rmap = create_default_map()
    assert rmap.next_table_id() == 9
    assert rmap.next_pickup_id() == "P3"
    assert rmap.next_entrance_id() == "E2"

    gap_map = RestaurantMap(
        entrances=[Entrance("E1", 1.0, 0.2, 1.0, 0.8), Entrance("E3", 3.0, 0.2, 1.0, 0.8)]
    )
    assert gap_map.next_entrance_id() == "E2"

    cloned = rmap.clone()
    cloned.tables[0].move_by(1.0, 1.0)
    assert rmap.tables[0].x == pytest.approx(8.0)
    assert cloned.tables[0].x == pytest.approx(9.0)


def test_compute_parking_slots_geometry_and_sorting() -> None:
    assert compute_parking_slots(None) == []
    assert compute_parking_slots(ParkingZone(0.0, 0.0, 0.5, 0.5)) == []

    zone = ParkingZone(0.5, 10.0, 4.0, 3.2)
    pickups = [PickupWaypoint("P1", 4.8, 12.2), PickupWaypoint("P2", 4.8, 10.8)]
    slots = compute_parking_slots(zone, PARKING_SLOT_SPACING, pickups)
    assert len(slots) == 12

    # Check edge margins > ROBOT_RADIUS (0.25m)
    for slot in slots:
        assert slot.x - zone.x > ROBOT_RADIUS
        assert (zone.x + zone.w) - slot.x > ROBOT_RADIUS
        assert slot.y - zone.y > ROBOT_RADIUS
        assert (zone.y + zone.h) - slot.y > ROBOT_RADIUS

    # Check pairwise distance >= 0.65m
    for i, a in enumerate(slots):
        for b in slots[i + 1 :]:
            assert a.distance_to(b) >= PARKING_SLOT_SPACING - 1e-9

    # Check sorted ascending by distance to pickup centroid (4.8, 11.5)
    centroid = Point2D(4.8, 11.5)
    dists = [slot.distance_to(centroid) for slot in slots]
    assert dists == sorted(dists)

    # Without pickup waypoints: sorted by x descending, then y descending
    slots_no_wp = compute_parking_slots(zone, PARKING_SLOT_SPACING, ())
    assert slots_no_wp[0].x >= slots_no_wp[-1].x
    assert [(round(s.x, 4), round(s.y, 4)) for s in slots_no_wp] == sorted(
        [(round(s.x, 4), round(s.y, 4)) for s in slots_no_wp],
        key=lambda p: (-p[0], -p[1]),
    )


def test_build_table_preset_layouts_and_sides() -> None:
    t1 = build_table_preset(1, 8.0, 10.5, w=1.2, h=1.2, chair_layout="2_tb", wp_side="left")
    assert [(c.x, c.y, c.r) for c in t1.chairs] == [
        (8.0, pytest.approx(11.3), DEFAULT_CHAIR_RADIUS),
        (8.0, pytest.approx(9.7), DEFAULT_CHAIR_RADIUS),
    ]
    assert t1.service_waypoint == Point2D(pytest.approx(7.0), pytest.approx(10.5))

    t2 = build_table_preset(2, 5.0, 5.0, w=1.2, h=1.0, chair_layout="2_lr", wp_side="right")
    assert len(t2.chairs) == 2
    assert t2.chairs[0].x == pytest.approx(5.0 - 0.6 - DEFAULT_CHAIR_RADIUS)
    assert t2.chairs[1].x == pytest.approx(5.0 + 0.6 + DEFAULT_CHAIR_RADIUS)
    assert t2.service_waypoint == Point2D(pytest.approx(6.0), pytest.approx(5.0))

    t3 = build_table_preset(3, 5.0, 5.0, w=1.2, h=1.2, chair_layout="4_sides", wp_side="top")
    assert len(t3.chairs) == 4
    assert t3.service_waypoint == Point2D(pytest.approx(5.0), pytest.approx(6.0))

    t4 = build_table_preset(4, 5.0, 5.0, w=1.6, h=1.0, chair_layout="4_tb", wp_side="bottom")
    assert len(t4.chairs) == 4
    assert {round(c.x, 3) for c in t4.chairs} == {4.6, 5.4}
    assert t4.service_waypoint == Point2D(pytest.approx(5.0), pytest.approx(4.1))

    with pytest.raises(ValueError):
        build_table_preset(5, 5.0, 5.0, chair_layout="unknown")
    with pytest.raises(ValueError):
        build_table_preset(5, 5.0, 5.0, wp_side="center")


def test_json_round_trip_and_schema_conformance(tmp_path: Path) -> None:
    rmap = create_default_map()
    target = tmp_path / "map.json"
    save_map(rmap, target)

    raw = json.loads(target.read_text(encoding="utf-8"))
    assert raw["width"] == 20.0
    assert raw["height"] == 14.0
    assert raw["resolution"] == 0.1
    assert raw["kitchen"]["parking_zone"] == {"x": 0.5, "y": 10.0, "w": 4.0, "h": 3.2}
    assert raw["tables"][0] == {
        "id": 1,
        "x": 8.0,
        "y": 10.5,
        "w": 1.2,
        "h": 1.2,
        "chairs": [
            {"x": 8.0, "y": 11.3, "r": 0.2},
            {"x": 8.0, "y": 9.7, "r": 0.2},
        ],
        "service_waypoint": {"x": 7.0, "y": 10.5},
    }
    assert raw["entrances"] == [{"id": "E1", "x": 9.2, "y": 0.2, "w": 1.6, "h": 0.8}]

    loaded = load_map(target)
    assert map_to_dict(loaded) == map_to_dict(rmap)

    # Backward-compatible load when "entrances" key is absent
    legacy_payload = map_to_dict(rmap)
    del legacy_payload["entrances"]
    legacy_loaded = map_from_dict(legacy_payload)
    assert legacy_loaded.entrances == []

    # None parking_zone round-trip
    no_pz = RestaurantMap(
        walls=[],
        kitchen=KitchenZone(parking_zone=None, pickup_waypoints=[]),
        tables=[],
    )
    assert map_from_dict(map_to_dict(no_pz)) == no_pz


def test_map_from_dict_and_load_map_errors(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(MapFormatError):
        load_map(bad_json)

    with pytest.raises(MapFormatError):
        map_from_dict({"width": 20.0})

    valid = map_to_dict(create_default_map())
    valid["width"] = True  # bool must not be accepted as float
    with pytest.raises(MapFormatError):
        map_from_dict(valid)

    valid2 = map_to_dict(create_default_map())
    valid2["tables"][0]["id"] = 0
    with pytest.raises(MapFormatError):
        map_from_dict(valid2)

    valid3 = map_to_dict(create_default_map())
    valid3["entrances"] = "not_a_list"
    with pytest.raises(MapFormatError):
        map_from_dict(valid3)

    valid4 = map_to_dict(create_default_map())
    valid4["entrances"] = [{"id": "", "x": 1.0, "y": 0.2, "w": 1.2, "h": 0.8}]
    with pytest.raises(MapFormatError):
        map_from_dict(valid4)

    valid5 = map_to_dict(create_default_map())
    valid5["entrances"] = [{"id": "E1", "x": 1.0, "y": 0.2, "w": 0.0, "h": 0.8}]
    with pytest.raises(MapFormatError):
        map_from_dict(valid5)


def test_validate_map_errors_and_warnings() -> None:
    # Missing parking zone, no pickups, no tables
    empty_map = RestaurantMap()
    issues = validate_map(empty_map)
    severities = {(i.severity, i.target) for i in issues}
    assert ("ERROR", "kitchen.parking_zone") in severities
    assert ("ERROR", "kitchen.pickup_waypoints") in severities
    assert ("ERROR", "entrances") in severities
    assert ("WARNING", "tables") in severities

    # N_max == 0 parking zone + duplicate IDs
    t1 = build_table_preset(1, 8.0, 10.5)
    t1_dup = build_table_preset(1, 11.2, 10.5)
    dup_map = RestaurantMap(
        kitchen=KitchenZone(
            parking_zone=ParkingZone(1.0, 1.0, 0.4, 0.4),
            pickup_waypoints=[PickupWaypoint("P1", 2.0, 2.0), PickupWaypoint("P1", 3.0, 2.0)],
        ),
        tables=[t1, t1_dup],
    )
    dup_issues = validate_map(dup_map)
    assert any(i.severity == "ERROR" and "N_max == 0" in i.message for i in dup_issues)
    assert any(i.severity == "ERROR" and "Duplicate table id 1" in i.message for i in dup_issues)
    assert any(i.severity == "ERROR" and "Duplicate pickup_waypoint id 'P1'" in i.message for i in dup_issues)

    # Warnings: out of bounds, inflated obstacle collision, distance > MAX_SERVICE_DISTANCE, parking overlap
    warn_table = Table(
        id=1,
        x=19.8,
        y=5.0,
        w=1.2,
        h=1.2,
        chairs=[Chair(19.8, 5.8, 0.2)],
        service_waypoint=Point2D(18.0, 5.0),  # distance 1.8m > 1.20m
    )
    assert warn_table.service_waypoint.distance_to(Point2D(warn_table.x, warn_table.y)) > MAX_SERVICE_DISTANCE
    warn_map = RestaurantMap(
        walls=[Wall(0.0, 0.0, 2.0, 2.0)],
        kitchen=KitchenZone(
            parking_zone=ParkingZone(1.0, 1.0, 2.0, 2.0),  # overlaps wall
            pickup_waypoints=[PickupWaypoint("P1", 2.0 + INFLATION_RADIUS - 0.05, 1.0)],
        ),
        tables=[warn_table],
        entrances=[Entrance("E1", 9.0, 0.2, 1.6, 0.8)],
    )
    warn_issues = validate_map(warn_map)
    # P1 lies in inflated wall[0] -> ERROR (PICKUP_IN_OBSTACLE); all other issues are WARNING
    pickup_errors = [i for i in warn_issues if i.severity == "ERROR"]
    assert len(pickup_errors) == 1
    assert pickup_errors[0].code == "PICKUP_IN_OBSTACLE"
    assert "inflated zone" in pickup_errors[0].message
    messages = "\n".join(i.message for i in warn_issues)
    assert "Parking zone overlaps wall[0]" in messages
    assert "outside map bounds" in messages
    assert "inflated zone" in messages
    assert "MAX_SERVICE_DISTANCE" in messages


def test_perimeter_walls_and_default_map_file() -> None:
    walls = create_perimeter_walls(20.0, 14.0, 0.2)
    assert len(walls) == 4
    # Ensure non-overlapping
    for i, w1 in enumerate(walls):
        b1 = w1.bounds
        for w2 in walls[i + 1 :]:
            b2 = w2.bounds
            overlaps = b1[0] < b2[2] and b1[2] > b2[0] and b1[1] < b2[3] and b1[3] > b2[1]
            assert not overlaps

    default_map = create_default_map()
    assert len(default_map.tables) == 8
    assert len(default_map.entrances) == 1
    assert default_map.entrances[0] == Entrance("E1", 9.2, 0.2, 1.6, 0.8)
    assert validate_map(default_map) == []
    assert len(compute_parking_slots(default_map.kitchen.parking_zone)) == 12

    default_path = Path("config/maps/default_map.json")
    assert default_path.is_file()
    loaded = load_map(default_path)
    assert map_to_dict(loaded) == map_to_dict(default_map)
    assert validate_map(loaded) == []
