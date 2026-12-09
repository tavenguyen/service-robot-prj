"""Unit tests for core.lidar.Lidar2D and LidarScan."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pytest

from core.lidar import Lidar2D, LidarScan
from core.models import (
    LIDAR_MAX_RANGE,
    LIDAR_NOISE_STD,
    LIDAR_NUM_RAYS,
    Chair,
    CircleObstacle,
    Entrance,
    KitchenZone,
    ParkingZone,
    Person,
    PersonState,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
)


@dataclass(frozen=True, slots=True)
class _RobotWithR:
    x: float
    y: float
    r: float


def _empty_map() -> RestaurantMap:
    return RestaurantMap(width=20.0, height=14.0, resolution=0.1)


def test_default_parameters_and_validation() -> None:
    rmap = _empty_map()
    lidar = Lidar2D(rmap)

    assert lidar.num_rays == LIDAR_NUM_RAYS == 120
    assert lidar.max_range == pytest.approx(LIDAR_MAX_RANGE)
    assert lidar.max_range == pytest.approx(4.0)
    assert lidar.noise_std == pytest.approx(LIDAR_NOISE_STD)
    assert lidar.noise_std == pytest.approx(0.01)

    assert lidar.relative_angles.shape == (120,)
    assert lidar.relative_angles.dtype == np.float64
    assert lidar.relative_angles[0] == pytest.approx(0.0)
    assert np.allclose(np.diff(lidar.relative_angles), math.radians(3.0))

    with pytest.raises(ValueError):
        Lidar2D(rmap, num_rays=0)
    with pytest.raises(ValueError):
        Lidar2D(rmap, num_rays=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Lidar2D(rmap, max_range=0.0)
    with pytest.raises(ValueError):
        Lidar2D(rmap, max_range=math.inf)
    with pytest.raises(ValueError):
        Lidar2D(rmap, noise_std=-0.01)
    with pytest.raises(ValueError):
        Lidar2D(rmap, noise_std=math.nan)


def test_analytical_raycast_walls_no_zero_division_warnings() -> None:
    rmap = _empty_map()
    # Wall along x in [7.0, 8.0], y in [4.0, 6.0]
    rmap.walls.append(Wall(x=7.0, y=4.0, w=1.0, h=2.0))
    # Wall above at x in [4.0, 6.0], y in [8.5, 9.0]
    rmap.walls.append(Wall(x=4.0, y=8.5, w=2.0, h=0.5))

    lidar = Lidar2D(rmap, num_rays=4, max_range=4.0, noise_std=0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scan = lidar.scan(5.0, 5.0, 0.0, add_noise=False)

    assert isinstance(scan, LidarScan)
    assert scan.world_angles.shape == (4,)
    assert scan.ranges.shape == (4,)
    assert scan.true_ranges.shape == (4,)
    assert scan.hits.shape == (4,)
    assert scan.endpoints.shape == (4, 2)

    # Ray 0 (0 deg, +X): hits wall at x=7.0 -> distance 2.0
    # Ray 1 (90 deg, +Y): hits wall at y=8.5 -> distance 3.5
    # Ray 2 (180 deg, -X): miss -> 4.0
    # Ray 3 (270 deg, -Y): miss -> 4.0
    assert np.allclose(scan.true_ranges, [2.0, 3.5, 4.0, 4.0])
    assert np.allclose(scan.ranges, scan.true_ranges)
    assert np.array_equal(scan.hits, [True, True, False, False])
    assert scan.hit_points.shape == (2, 2)
    assert np.allclose(scan.hit_points, [[7.0, 5.0], [5.0, 8.5]])


def test_analytical_raycast_table_and_chair_and_rebuild_cache() -> None:
    rmap = _empty_map()
    table = Table(
        id=1,
        x=8.0,
        y=5.0,
        w=2.0,
        h=1.0,
        chairs=[Chair(x=5.0, y=7.0, r=0.25)],
        service_waypoint=Point2D(8.0, 3.8),
    )
    rmap.tables.append(table)

    lidar = Lidar2D(rmap, num_rays=4, max_range=4.0)
    scan = lidar.scan(5.0, 5.0, 0.0, add_noise=False)

    # +X hits table left edge at x = 8.0 - 1.0 = 7.0 -> distance 2.0
    # +Y hits chair bottom at y = 7.0 - 0.25 = 6.75 -> distance 1.75
    assert np.allclose(scan.true_ranges, [2.0, 1.75, 4.0, 4.0])
    assert np.array_equal(scan.hits, [True, True, False, False])

    # Move table & chair, then rebuild cache
    table.move_by(1.0, 0.0)
    lidar.rebuild_static_cache()
    scan_moved = lidar.scan(5.0, 5.0, 0.0, add_noise=False)
    # +X now hits table at x = 8.0 -> distance 3.0; chair moved to (6.0, 7.0) so +Y misses
    assert np.allclose(scan_moved.true_ranges, [3.0, 4.0, 4.0, 4.0])
    assert np.array_equal(scan_moved.hits, [True, False, False, False])


def test_analytical_raycast_dynamic_people_and_other_robots_with_self_filter() -> None:
    rmap = _empty_map()
    lidar = Lidar2D(rmap, num_rays=4, max_range=4.0)

    people = [
        Person(id="p_enter", x=7.5, y=5.0, radius=0.25, state=PersonState.ENTERING),
        Person(id="p_exit", x=5.0, y=7.5, radius=0.25, state=PersonState.EXITING),
        Person(
            id="p_roam",
            x=3.0,
            y=5.0,
            radius=0.30,
            state=PersonState.SEATED_WAITING,
            is_roaming=True,
        ),
    ]
    other_robots = [
        CircleObstacle(x=5.0, y=5.0, radius=0.25),  # self at exact same pose -> skipped
        _RobotWithR(x=5.0, y=2.5, r=0.25),  # -Y hit at distance 2.5 - 0.25 = 2.25
    ]

    scan = lidar.scan(
        5.0,
        5.0,
        0.0,
        people=people,
        other_robots=other_robots,
        add_noise=False,
    )

    assert np.allclose(scan.true_ranges, [2.25, 2.25, 1.70, 2.25])
    assert np.all(scan.hits)


def test_virtual_zones_and_seated_people_do_not_block_rays() -> None:
    rmap = RestaurantMap(
        width=20.0,
        height=14.0,
        resolution=0.1,
        kitchen=KitchenZone(
            parking_zone=ParkingZone(x=6.0, y=4.0, w=2.0, h=2.0),
            pickup_waypoints=[PickupWaypoint(id="P1", x=5.0, y=6.5)],
        ),
        entrances=[Entrance(id="E1", x=2.0, y=4.0, w=1.5, h=2.0)],
    )
    # Table placed far away so only its service_waypoint is in ray path
    rmap.tables.append(
        Table(
            id=1,
            x=15.0,
            y=10.0,
            w=1.0,
            h=1.0,
            chairs=[],
            service_waypoint=Point2D(5.0, 3.0),
        )
    )

    seated_and_exited = [
        Person(id="p_wait", x=7.0, y=5.0, radius=0.25, state=PersonState.SEATED_WAITING),
        Person(id="p_eat", x=5.0, y=7.0, radius=0.25, state=PersonState.EATING),
        Person(id="p_gone", x=3.0, y=5.0, radius=0.25, state=PersonState.EXITED),
    ]

    lidar = Lidar2D(rmap, num_rays=4, max_range=4.0)
    scan_default = lidar.scan(5.0, 5.0, 0.0, people=seated_and_exited, add_noise=False)

    assert not np.any(scan_default.hits)
    assert np.allclose(scan_default.true_ranges, [4.0, 4.0, 4.0, 4.0])
    assert scan_default.hit_points.shape == (0, 2)

    scan_with_seated = lidar.scan(
        5.0,
        5.0,
        0.0,
        people=seated_and_exited,
        include_seated_people=True,
        add_noise=False,
    )
    # SEATED_WAITING (+X) and EATING (+Y) block at 1.75; EXITED (-X) still ignored
    assert np.array_equal(scan_with_seated.hits, [True, True, False, False])
    assert np.allclose(scan_with_seated.true_ranges, [1.75, 1.75, 4.0, 4.0])


def test_gaussian_noise_with_seeded_rng_and_pose_rotation() -> None:
    rmap = _empty_map()
    rmap.walls.append(Wall(x=7.0, y=0.0, w=1.0, h=14.0))

    rng = np.random.default_rng(42)
    lidar = Lidar2D(rmap, num_rays=120, max_range=4.0, noise_std=0.01, rng=rng)
    theta = math.pi / 4.0
    scan = lidar.scan(5.0, 5.0, theta, add_noise=True)

    assert np.allclose(scan.world_angles, theta + scan.relative_angles)
    assert np.any(scan.hits)
    assert np.any(~scan.hits)

    # Non-hit rays stay exactly at max_range
    assert np.all(scan.ranges[~scan.hits] == lidar.max_range)
    assert np.all(scan.true_ranges[~scan.hits] == lidar.max_range)

    # Hit rays have noise applied and stay clipped within [0.0, max_range]
    assert np.all(scan.ranges >= 0.0)
    assert np.all(scan.ranges <= lidar.max_range)
    assert not np.allclose(scan.ranges[scan.hits], scan.true_ranges[scan.hits])
    assert np.all(np.abs(scan.ranges[scan.hits] - scan.true_ranges[scan.hits]) < 0.1)

    # Endpoints match ranges along world_angles and hit_points == endpoints[hits]
    expected_endpoints = np.column_stack(
        (
            scan.origin_x + scan.ranges * np.cos(scan.world_angles),
            scan.origin_y + scan.ranges * np.sin(scan.world_angles),
        )
    )
    assert np.allclose(scan.endpoints, expected_endpoints)
    assert np.allclose(scan.hit_points, scan.endpoints[scan.hits])
