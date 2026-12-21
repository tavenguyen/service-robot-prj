"""Comprehensive unit tests for core.map_validator."""

from __future__ import annotations

import numpy as np

from core import (
    MAX_SERVICE_DISTANCE,
    Chair,
    Entrance,
    KitchenZone,
    MapAuditReport,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    ReadinessCheck,
    RestaurantMap,
    Table,
    ValidationIssue,
    Wall,
    audit_map,
    build_table_preset,
    create_default_map,
    create_perimeter_walls,
    load_map,
    validate_map,
)
from core.map_io import ValidationIssue as MapIOValidationIssue
from core.map_io import validate_map as map_io_validate_map


def _base_valid_map() -> RestaurantMap:
    """Return a minimal valid closed-perimeter map with 1 parking zone, 1 pickup, and 1 table."""
    return RestaurantMap(
        width=10.0,
        height=10.0,
        resolution=0.1,
        walls=create_perimeter_walls(10.0, 10.0, 0.2),
        kitchen=KitchenZone(
            parking_zone=ParkingZone(1.0, 7.0, 2.0, 2.0),
            pickup_waypoints=[PickupWaypoint("P1", 3.8, 8.0)],
        ),
        tables=[build_table_preset(1, 6.0, 5.0)],
        entrances=[Entrance("E1", 4.2, 0.2, 1.6, 0.8)],
    )


def _codes(report: MapAuditReport) -> set[str]:
    return {issue.code for issue in report.issues}


def test_reexports_and_default_map_audit() -> None:
    assert MapIOValidationIssue is ValidationIssue
    assert map_io_validate_map is validate_map

    default_map = create_default_map()
    report = audit_map(default_map)

    assert report.is_ready
    assert report.error_count == 0
    assert report.warning_count == 0
    assert report.issues == []
    assert len(report.usable_parking_slots) == 12
    assert report.blocked_parking_slots == []
    assert report.unreachable_targets == frozenset()
    assert report.reachable_mask.shape == (140, 200)
    assert report.reachable_mask.dtype == np.bool_
    assert np.any(report.reachable_mask)
    assert report.free_space_ratio > 0.15

    assert [c.key for c in report.checklist] == [
        "perimeter",
        "parking",
        "pickup",
        "tables",
        "entrance",
        "reachability",
    ]
    assert all(isinstance(c, ReadinessCheck) and c.status == "PASS" for c in report.checklist)
    assert validate_map(default_map) == []

    loaded_report = audit_map(load_map("config/maps/default_map.json"))
    assert len(loaded_report.checklist) == 6
    assert all(c.status == "PASS" for c in loaded_report.checklist)
    assert loaded_report.issues == []


def test_missing_parking_and_missing_pickup_and_no_tables() -> None:
    rmap = RestaurantMap(
        width=10.0,
        height=10.0,
        walls=create_perimeter_walls(10.0, 10.0, 0.2),
        kitchen=KitchenZone(parking_zone=None, pickup_waypoints=[]),
        tables=[],
    )
    report = audit_map(rmap)
    assert not report.is_ready
    assert "MISSING_PARKING_ZONE" in _codes(report)
    assert "MISSING_PICKUP_WAYPOINT" in _codes(report)
    assert "MISSING_ENTRANCE" in _codes(report)
    assert "NO_TABLES" in _codes(report)
    assert report.usable_parking_slots == []
    assert not np.any(report.reachable_mask)

    by_key = {c.key: c for c in report.checklist}
    assert by_key["parking"].status == "FAIL"
    assert by_key["pickup"].status == "FAIL"
    assert by_key["tables"].status == "WARN"
    assert by_key["entrance"].status == "FAIL"
    assert by_key["reachability"].status == "FAIL"


def test_zero_parking_capacity_and_no_usable_parking_slot() -> None:
    # Tiny parking zone -> N_max == 0
    rmap_zero = _base_valid_map()
    rmap_zero.kitchen.parking_zone = ParkingZone(1.0, 7.0, 0.4, 0.4)
    rep_zero = audit_map(rmap_zero)
    assert "ZERO_PARKING_CAPACITY" in _codes(rep_zero)
    assert not rep_zero.is_ready

    # Parking zone big enough for 1 slot at 0.90m spacing, but wall blocks that slot
    rmap_blocked = _base_valid_map()
    rmap_blocked.kitchen.parking_zone = ParkingZone(1.0, 7.0, 1.0, 1.0)
    rmap_blocked.walls.append(Wall(1.3, 7.3, 0.4, 0.4))
    rep_blocked = audit_map(rmap_blocked)
    assert "NO_USABLE_PARKING_SLOT" in _codes(rep_blocked)
    assert len(rep_blocked.usable_parking_slots) == 0
    assert len(rep_blocked.blocked_parking_slots) == 1
    assert not rep_blocked.is_ready


def test_partial_blocked_slots_and_parking_overlaps_obstacle() -> None:
    rmap = _base_valid_map()
    # Parking zone (1..3, 7..9) has 9 slots; place a wall overlapping its bottom-left corner
    rmap.walls.append(Wall(1.0, 7.0, 0.5, 0.5))
    report = audit_map(rmap)
    assert "PARTIAL_BLOCKED_SLOTS" in _codes(report)
    assert "PARKING_OVERLAPS_OBSTACLE" in _codes(report)
    assert len(report.usable_parking_slots) > 0
    assert len(report.blocked_parking_slots) > 0

    by_key = {c.key: c for c in report.checklist}
    assert by_key["parking"].status == "WARN"

    # Also test parking overlapping a table and a chair
    rmap2 = _base_valid_map()
    rmap2.tables.append(Table(2, 2.0, 8.0, 0.8, 0.8, [Chair(3.1, 8.0, 0.2)], Point2D(4.0, 8.0)))
    rep2 = audit_map(rmap2)
    parking_overlap_msgs = [
        i.message for i in rep2.issues if i.code == "PARKING_OVERLAPS_OBSTACLE"
    ]
    assert any("table 2" in m for m in parking_overlap_msgs)


def test_duplicate_ids_and_waypoint_in_obstacle() -> None:
    rmap = _base_valid_map()
    rmap.kitchen.pickup_waypoints.append(PickupWaypoint("P1", 5.0, 8.0))
    rmap.kitchen.pickup_waypoints.append(PickupWaypoint("P_WALL", 0.35, 5.0))  # inside wall[2] pad
    t_dup = build_table_preset(1, 3.5, 3.0)
    # Force table 1's service_waypoint inside table 1 itself
    rmap.tables[0].service_waypoint = Point2D(rmap.tables[0].x, rmap.tables[0].y)
    rmap.tables.append(t_dup)

    report = audit_map(rmap)
    codes = _codes(report)
    assert "DUPLICATE_PICKUP_ID" in codes
    assert "DUPLICATE_TABLE_ID" in codes
    assert "PICKUP_IN_OBSTACLE" in codes
    assert "SERVICE_WP_IN_OBSTACLE" in codes
    assert "pickup:P_WALL" in report.unreachable_targets
    assert "table:1.service_waypoint" in report.unreachable_targets
    assert not report.is_ready


def test_unreachable_pickup_and_unreachable_table() -> None:
    rmap = _base_valid_map()
    # Seal off the right half of the 10x10 map with a full-height dividing wall at x=4.4..4.6
    rmap.walls.append(Wall(4.4, 0.2, 0.2, 9.6))
    # Add an isolated pickup on the right side (not inside obstacle, but unreachable)
    rmap.kitchen.pickup_waypoints.append(PickupWaypoint("P2", 8.0, 8.0))

    report = audit_map(rmap)
    codes = _codes(report)
    assert "UNREACHABLE_PICKUP" in codes
    assert "UNREACHABLE_TABLE" in codes
    assert "PICKUP_IN_OBSTACLE" not in codes
    assert "SERVICE_WP_IN_OBSTACLE" not in codes
    assert "pickup:P2" in report.unreachable_targets
    assert "table:1.service_waypoint" in report.unreachable_targets
    assert not report.is_ready

    by_key = {c.key: c for c in report.checklist}
    assert by_key["reachability"].status == "FAIL"


def test_table_overlaps_wall_and_table_overlaps_table() -> None:
    rmap = _base_valid_map()
    rmap.walls.append(Wall(5.8, 4.8, 0.5, 0.5))  # overlaps table 1
    rmap.tables.append(build_table_preset(2, 6.5, 5.0))  # overlaps table 1

    report = audit_map(rmap)
    codes = _codes(report)
    assert "TABLE_OVERLAPS_WALL" in codes
    assert "TABLE_OVERLAPS_TABLE" in codes

    overlap_issue = next(i for i in report.issues if i.code == "TABLE_OVERLAPS_TABLE")
    assert overlap_issue.location is not None
    assert overlap_issue.secondary_location is not None


def test_open_perimeter_thin_wall_and_low_free_space() -> None:
    # Remove top and right perimeter walls -> OPEN_PERIMETER
    rmap = _base_valid_map()
    rmap.walls = [rmap.walls[0], rmap.walls[2]]  # only bottom and left
    rmap.walls.append(Wall(5.0, 1.0, 0.05, 1.0))  # thin wall (< 0.1 resolution)

    report = audit_map(rmap)
    codes = _codes(report)
    assert "OPEN_PERIMETER" in codes
    assert "THIN_WALL" in codes
    open_issue = next(i for i in report.issues if i.code == "OPEN_PERIMETER")
    assert "top" in open_issue.message and "right" in open_issue.message

    # Huge wall filling almost the entire map -> LOW_FREE_SPACE (< 15%)
    rmap_crowded = RestaurantMap(
        width=10.0,
        height=10.0,
        walls=[Wall(0.0, 0.0, 9.5, 9.5)],
        kitchen=KitchenZone(parking_zone=None, pickup_waypoints=[]),
        tables=[],
    )
    rep_crowded = audit_map(rmap_crowded)
    assert rep_crowded.free_space_ratio < 0.15
    assert "LOW_FREE_SPACE" in _codes(rep_crowded)


def test_proximity_and_placement_warnings() -> None:
    rmap = _base_valid_map()
    # Second pickup too close to P1 (3.8, 8.0) and another inside parking zone (1..3, 7..9)
    rmap.kitchen.pickup_waypoints.append(PickupWaypoint("P2", 4.1, 8.0))
    rmap.kitchen.pickup_waypoints.append(PickupWaypoint("P3", 2.0, 8.0))

    # Second table with service_waypoint too close to table 1's (5.0, 5.0) and > MAX_SERVICE_DISTANCE
    t2 = Table(
        id=2,
        x=7.5,
        y=3.0,
        w=1.2,
        h=1.2,
        chairs=[],  # TABLE_NO_CHAIRS
        service_waypoint=Point2D(5.2, 5.0),  # distance > MAX_SERVICE_DISTANCE and < 0.65m from t1 sw
    )
    assert t2.service_waypoint.distance_to(Point2D(t2.x, t2.y)) > MAX_SERVICE_DISTANCE
    rmap.tables.append(t2)

    report = audit_map(rmap)
    codes = _codes(report)
    assert "PICKUPS_TOO_CLOSE" in codes
    assert "PICKUP_INSIDE_PARKING" in codes
    assert "SERVICE_WPS_TOO_CLOSE" in codes
    assert "SERVICE_WP_TOO_FAR" in codes
    assert "TABLE_NO_CHAIRS" in codes

    close_pickup = next(i for i in report.issues if i.code == "PICKUPS_TOO_CLOSE")
    assert close_pickup.location == Point2D(3.8, 8.0)
    assert close_pickup.secondary_location == Point2D(4.1, 8.0)


def test_out_of_bounds_and_chair_overlap() -> None:
    rmap = RestaurantMap(
        width=10.0,
        height=10.0,
        walls=[
            Wall(-0.5, 0.0, 2.0, 0.2),  # out of bounds
        ],
        kitchen=KitchenZone(
            parking_zone=ParkingZone(8.5, 8.5, 2.0, 2.0),  # out of bounds
            pickup_waypoints=[PickupWaypoint("P1", 10.5, 5.0)],  # out of bounds
        ),
        tables=[
            Table(
                id=1,
                x=9.8,
                y=5.0,
                w=1.2,
                h=1.2,
                chairs=[Chair(10.1, 5.0, 0.2)],  # out of bounds
                service_waypoint=Point2D(10.2, 5.0),  # out of bounds
            ),
            Table(
                id=2,
                x=3.0,
                y=3.0,
                w=1.2,
                h=1.2,
                chairs=[Chair(1.0, 0.25, 0.2)],  # overlaps wall[0]
                service_waypoint=Point2D(2.0, 3.0),
            ),
            Table(
                id=3,
                x=5.0,
                y=3.0,
                w=1.2,
                h=1.2,
                chairs=[
                    Chair(3.0, 3.0, 0.2),  # overlaps table 2
                ],
                service_waypoint=Point2D(6.0, 3.0),
            ),
        ],
    )
    # Add a chair-chair overlap between table 2 and table 4
    rmap.tables.append(
        Table(
            id=4,
            x=7.0,
            y=3.0,
            w=1.2,
            h=1.2,
            chairs=[Chair(1.1, 0.25, 0.2)],  # overlaps table 2's chair at (1.0, 0.25)
            service_waypoint=Point2D(7.0, 4.0),
        )
    )

    report = audit_map(rmap)
    oob_targets = {i.target for i in report.issues if i.code == "OUT_OF_BOUNDS"}
    assert "wall[0]" in oob_targets
    assert "kitchen.parking_zone" in oob_targets
    assert "pickup:P1" in oob_targets
    assert "table:1" in oob_targets
    assert "table:1.chair[0]" in oob_targets
    assert "table:1.service_waypoint" in oob_targets

    chair_overlaps = [i for i in report.issues if i.code == "CHAIR_OVERLAP"]
    assert {i.target for i in chair_overlaps} >= {"table:2", "table:3", "table:4"}


def test_entrance_validation_edge_cases() -> None:
    # 1. DUPLICATE_ENTRANCE_ID, ENTRANCE_TOO_SMALL, OUT_OF_BOUNDS,
    #    ENTRANCE_OVERLAPS_TABLE, ENTRANCE_OVERLAPS_PARKING, ENTRANCE_IN_OBSTACLE
    rmap = _base_valid_map()
    rmap.entrances = [
        Entrance("E1", 4.2, 0.2, 1.6, 0.8),
        # Duplicate id, too small, and inside wall[0] + inflated zone (0..0.5)
        Entrance("E1", 2.0, 0.05, 0.4, 0.3),
        # Overlaps table 1 (center 6,5 -> bounds 5.4..6.6, 4.4..5.6)
        Entrance("E_TBL", 5.5, 4.5, 1.0, 1.0),
        # Overlaps parking zone (1..3, 7..9)
        Entrance("E_PK", 1.5, 7.5, 1.0, 1.0),
        # Extends out of bounds
        Entrance("E_OOB", 9.5, 0.2, 1.0, 0.8),
    ]
    report = audit_map(rmap)
    codes = _codes(report)
    assert "DUPLICATE_ENTRANCE_ID" in codes
    assert "ENTRANCE_TOO_SMALL" in codes
    assert "ENTRANCE_IN_OBSTACLE" in codes
    assert "ENTRANCE_OVERLAPS_TABLE" in codes
    assert "ENTRANCE_OVERLAPS_PARKING" in codes
    assert any(
        i.code == "OUT_OF_BOUNDS" and i.target == "entrance:E_OOB" for i in report.issues
    )
    assert "entrance:E1" in report.unreachable_targets
    assert not report.is_ready
    by_key = {c.key: c for c in report.checklist}
    assert by_key["entrance"].status == "FAIL"

    # 2. UNREACHABLE_ENTRANCE (free cell exists inside entrance, but sealed off by a wall)
    rmap_unreach = _base_valid_map()
    rmap_unreach.walls.append(Wall(4.4, 0.2, 0.2, 9.6))  # seals right side
    rmap_unreach.entrances = [Entrance("E_ISO", 7.0, 0.6, 1.6, 0.8)]
    rep_unreach = audit_map(rmap_unreach)
    assert "UNREACHABLE_ENTRANCE" in _codes(rep_unreach)
    assert "ENTRANCE_IN_OBSTACLE" not in _codes(rep_unreach)
    assert "entrance:E_ISO" in rep_unreach.unreachable_targets
    assert {c.key: c for c in rep_unreach.checklist}["reachability"].status == "FAIL"


def test_entrance_covers_open_perimeter_doorway_gap() -> None:
    rmap = _base_valid_map()
    # Replace bottom wall (0..10, y=0..0.2) with two segments leaving a 2.0m doorway gap (4.0..6.0)
    rmap.walls = [
        Wall(0.0, 0.0, 4.0, 0.2),
        Wall(6.0, 0.0, 4.0, 0.2),
        rmap.walls[1],
        rmap.walls[2],
        rmap.walls[3],
    ]
    # Gap of 2.0m on 10m edge = 80% < 90%, so without an entrance covering it -> OPEN_PERIMETER
    rmap.entrances = [Entrance("E1", 4.2, 5.0, 1.6, 0.8)]  # placed away from bottom edge
    rep_open = audit_map(rmap)
    assert "OPEN_PERIMETER" in _codes(rep_open)

    # Place entrance in the doorway gap along y=0.0..0.8 -> covers the bottom edge -> no OPEN_PERIMETER
    rmap.entrances = [Entrance("E1", 4.0, 0.0, 2.0, 0.8)]
    rep_covered = audit_map(rmap)
    assert "OPEN_PERIMETER" not in _codes(rep_covered)
    assert rep_covered.is_ready
    assert all(c.status == "PASS" for c in rep_covered.checklist)
