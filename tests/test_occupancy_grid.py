"""Unit tests for core.occupancy_grid (GlobalOccupancyGrid & LocalOccupancyGrid)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from core.map_io import load_map
from core.models import (
    INFLATION_RADIUS,
    Chair,
    Entrance,
    KitchenZone,
    ParkingZone,
    PickupWaypoint,
    Point2D,
    RestaurantMap,
    Table,
    Wall,
)
from core.occupancy_grid import (
    CELL_FREE,
    CELL_OCCUPIED,
    GlobalOccupancyGrid,
    LocalOccupancyGrid,
)


def test_global_grid_default_map_shape_dtype_and_inflation() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)

    assert grid.rows == 140
    assert grid.cols == 200
    assert grid.raw_grid.shape == (140, 200)
    assert grid.grid.shape == (140, 200)
    assert grid.raw_grid.dtype == np.uint8
    assert grid.grid.dtype == np.uint8
    assert set(np.unique(grid.raw_grid).tolist()).issubset({CELL_FREE, CELL_OCCUPIED})
    assert set(np.unique(grid.grid).tolist()).issubset({CELL_FREE, CELL_OCCUPIED})

    assert grid.inflation_radius == pytest.approx(INFLATION_RADIUS)
    # Inflated grid must have strictly more occupied cells than raw_grid, and raw_grid <= grid.
    assert int(np.sum(grid.grid)) > int(np.sum(grid.raw_grid))
    assert np.all(grid.raw_grid <= grid.grid)
    assert 0.0 < grid.free_space_ratio() < 1.0
    assert grid.occupied_bool_mask().dtype == np.bool_
    assert np.array_equal(grid.occupied_bool_mask(), grid.grid == CELL_OCCUPIED)


def test_global_grid_virtual_zones_remain_free() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)

    # Pickup waypoints, table service waypoints, and entrance centers are virtual zones.
    for wp in rmap.kitchen.pickup_waypoints:
        assert grid.is_world_point_free(wp.x, wp.y), f"Pickup {wp.id} should be free"

    for table in rmap.tables:
        sw = table.service_waypoint
        assert grid.is_world_point_free(sw.x, sw.y), f"Table {table.id} service_waypoint should be free"

    for entrance in rmap.entrances:
        c = entrance.center
        assert grid.is_world_point_free(c.x, c.y), f"Entrance {entrance.id} center should be free"

    if rmap.kitchen.parking_zone is not None:
        pz = rmap.kitchen.parking_zone
        assert grid.is_world_point_free(pz.x + pz.w / 2.0, pz.y + pz.h / 2.0)


def test_global_grid_invalid_inflation_radius() -> None:
    rmap = RestaurantMap(width=4.0, height=4.0)
    with pytest.raises(ValueError):
        GlobalOccupancyGrid(rmap, inflation_radius=-0.1)
    with pytest.raises(ValueError):
        GlobalOccupancyGrid(rmap, inflation_radius=float("nan"))
    with pytest.raises(ValueError):
        GlobalOccupancyGrid(rmap, inflation_radius=float("inf"))


def test_world_grid_conversions_and_bounds() -> None:
    rmap = RestaurantMap(width=5.0, height=4.0, resolution=0.1)
    grid = GlobalOccupancyGrid(rmap, inflation_radius=0.0)

    assert grid.world_to_grid(0.0, 0.0) == (0, 0)
    assert grid.world_to_grid(5.0, 4.0) == (39, 49)
    assert grid.world_to_grid(-0.01, 1.0) is None
    assert grid.world_to_grid(1.0, 4.01) is None
    assert grid.world_to_grid(float("nan"), 1.0) is None

    pt = grid.grid_to_world(0, 0)
    assert pt.x == pytest.approx(0.05)
    assert pt.y == pytest.approx(0.05)

    assert grid.in_bounds(0, 0)
    assert grid.in_bounds(39, 49)
    assert not grid.in_bounds(-1, 0)
    assert not grid.in_bounds(40, 0)
    assert not grid.in_bounds(0, 50)

    assert grid.is_occupied(-1, 0) is True
    assert grid.is_free(-1, 0) is False
    assert grid.is_world_point_free(-1.0, 1.0) is False

    with pytest.raises(IndexError):
        grid.grid_to_world(-1, 0)
    with pytest.raises(IndexError):
        grid.grid_to_world(40, 0)


def test_find_nearest_free_cell_from_inflated_zone_and_clamping() -> None:
    rmap = RestaurantMap(
        width=6.0,
        height=6.0,
        resolution=0.1,
        walls=[Wall(0.0, 0.0, 1.0, 6.0)],
        kitchen=KitchenZone(
            parking_zone=ParkingZone(3.0, 3.0, 1.0, 1.0),
            pickup_waypoints=[PickupWaypoint("P1", 2.5, 3.0)],
        ),
        tables=[
            Table(
                id=1,
                x=4.5,
                y=4.5,
                w=0.8,
                h=0.8,
                chairs=[Chair(4.5, 3.8)],
                service_waypoint=Point2D(3.5, 4.5),
            )
        ],
        entrances=[Entrance("E1", 2.5, 0.0, 1.0, 0.5)],
    )
    grid = GlobalOccupancyGrid(rmap, inflation_radius=0.30)

    # Inside the inflated wall zone (wall x in [0, 1.0], inflated up to 1.30).
    qx, qy = 1.15, 3.05
    assert not grid.is_world_point_free(qx, qy)
    nearest = grid.find_nearest_free_cell(qx, qy)
    assert nearest is not None
    assert grid.is_free(*nearest)

    # Verify it is the exact Euclidean-nearest free cell across the entire grid.
    nearest_pt = grid.grid_to_world(*nearest)
    best_dist = math.hypot(nearest_pt.x - qx, nearest_pt.y - qy)
    free_rows, free_cols = np.where(grid.grid == CELL_FREE)
    all_dists = np.hypot(
        (free_cols + 0.5) * grid.resolution - qx,
        (free_rows + 0.5) * grid.resolution - qy,
    )
    assert best_dist == pytest.approx(float(np.min(all_dists)), abs=1e-12)

    # Already free point returns its own cell immediately.
    free_cell = grid.find_nearest_free_cell(2.5, 3.0)
    assert free_cell == grid.world_to_grid(2.5, 3.0)

    # Slightly outside map bounds clamps to nearest valid cell and finds nearest free cell.
    clamped_free = grid.find_nearest_free_cell(2.5, -0.05)
    assert clamped_free == (0, 25)

    # Search radius too small returns None.
    assert grid.find_nearest_free_cell(0.2, 3.0, max_search_radius_m=0.5) is None


def test_local_occupancy_grid_window_projection_and_clearing() -> None:
    local = LocalOccupancyGrid()
    assert local.rows == 80
    assert local.cols == 80
    assert local.grid.shape == (80, 80)
    assert local.grid.dtype == np.uint8

    cx, cy = 10.0, 7.0
    hits = np.array(
        [
            [cx, cy],              # center -> (40, 40)
            [cx - 3.95, cy - 3.95],  # bottom-left corner -> (0, 0)
            [cx + 3.95, cy + 3.95],  # top-right corner -> (79, 79)
            [cx + 4.5, cy],        # out of window (filtered)
            [cx, cy - 4.1],        # out of window (filtered)
        ],
        dtype=np.float64,
    )
    local.update_from_points(cx, cy, hits)

    assert local.origin_x == pytest.approx(cx - 4.0)
    assert local.origin_y == pytest.approx(cy - 4.0)
    assert local.world_to_local(cx + 4.5, cy) is None
    assert local.world_to_local(cx, cy - 4.1) is None

    assert local.grid[40, 40] == CELL_OCCUPIED
    assert local.grid[0, 0] == CELL_OCCUPIED
    assert local.grid[79, 79] == CELL_OCCUPIED
    assert int(np.sum(local.grid)) == 3

    w_pt = local.local_to_world(40, 40)
    assert w_pt.x == pytest.approx(10.05)
    assert w_pt.y == pytest.approx(7.05)

    # Moving the robot clears previous hits and projects new Point2D sequence via update_from_scan.
    scan = SimpleNamespace(
        origin_x=2.0,
        origin_y=3.0,
        hit_points=[Point2D(2.05, 3.05)],
    )
    local.update_from_scan(scan)
    assert local.grid[0, 0] == CELL_FREE
    assert local.grid[79, 79] == CELL_FREE
    assert local.grid[40, 40] == CELL_OCCUPIED
    assert int(np.sum(local.grid)) == 1
