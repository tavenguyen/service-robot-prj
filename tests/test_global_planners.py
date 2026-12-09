"""Unit tests for core.global_planners (A* and Dijkstra)."""

from __future__ import annotations

import pytest

from core.global_planners import PlanResult, plan_astar, plan_dijkstra, plan_path
from core.map_io import compute_parking_slots, load_map
from core.models import PlannerType, Point2D, RestaurantMap, Wall
from core.occupancy_grid import GlobalOccupancyGrid


def _get_default_parking_start(rmap: RestaurantMap) -> Point2D:
    slots = compute_parking_slots(
        rmap.kitchen.parking_zone,
        pickup_waypoints=rmap.kitchen.pickup_waypoints,
    )
    assert slots, "default_map.json should have at least one parking slot"
    return slots[0]


def test_astar_and_dijkstra_default_map_all_targets() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)
    start = _get_default_parking_start(rmap)

    targets: list[tuple[str, Point2D]] = [
        (f"pickup:{wp.id}", Point2D(wp.x, wp.y)) for wp in rmap.kitchen.pickup_waypoints
    ] + [(f"table:{t.id}", t.service_waypoint) for t in rmap.tables]

    assert len(rmap.tables) == 8

    for label, goal in targets:
        res_astar = plan_astar(grid, start, goal)
        res_dijkstra = plan_dijkstra(grid, start, goal)

        for res in (res_astar, res_dijkstra):
            assert isinstance(res, PlanResult)
            assert res.success is True, f"{res.algorithm.value} failed to reach {label}"
            assert len(res.path) >= 2, f"Path too short for {label}"
            assert res.path_length > 0.0
            assert res.plan_time_ms >= 0.0
            assert res.visited_nodes > 0
            assert res.start_snapped is False
            assert res.goal_snapped is False
            for pt in res.path:
                assert grid.is_world_point_free(pt.x, pt.y), (
                    f"Waypoint ({pt.x}, {pt.y}) for {label} is not free"
                )

        assert res_astar.algorithm == PlannerType.ASTAR
        assert res_dijkstra.algorithm == PlannerType.DIJKSTRA
        assert res_astar.path_length == pytest.approx(res_dijkstra.path_length, abs=1e-6)


def test_astar_visits_strictly_fewer_nodes_than_dijkstra_on_long_path() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)
    start = _get_default_parking_start(rmap)
    table_8 = next(t for t in rmap.tables if t.id == 8)

    res_astar = plan_astar(grid, start, table_8.service_waypoint)
    res_dijkstra = plan_dijkstra(grid, start, table_8.service_waypoint)

    assert res_astar.success is True
    assert res_dijkstra.success is True
    assert res_astar.path_length == pytest.approx(res_dijkstra.path_length, abs=1e-6)
    assert res_astar.visited_nodes < res_dijkstra.visited_nodes


def test_start_snapped_when_in_inflated_obstacle_zone() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)
    # Place start inside the inflated zone adjacent to a wall (e.g. near left wall x=0.1, y=5.0)
    inflated_start = Point2D(0.1, 5.0)
    assert not grid.is_world_point_free(inflated_start.x, inflated_start.y)

    goal = rmap.tables[0].service_waypoint
    res_astar = plan_astar(grid, inflated_start, goal)
    res_dijkstra = plan_dijkstra(grid, inflated_start, goal)

    for res in (res_astar, res_dijkstra):
        assert res.success is True
        assert res.start_snapped is True
        assert res.goal_snapped is False
        assert len(res.path) >= 2
        assert grid.is_world_point_free(res.path[0].x, res.path[0].y)


def test_unreachable_goal_returns_failure() -> None:
    # Create a 4m x 4m map split in half by a solid vertical wall from y=0 to y=4.
    rmap = RestaurantMap(
        width=4.0,
        height=4.0,
        resolution=0.1,
        walls=[Wall(x=1.8, y=0.0, w=0.4, h=4.0)],
    )
    grid = GlobalOccupancyGrid(rmap)
    start = Point2D(0.8, 2.0)
    goal = Point2D(3.2, 2.0)

    for fn in (plan_astar, plan_dijkstra):
        res = fn(grid, start, goal)
        assert res.success is False
        assert res.path == []
        assert res.path_length == 0.0
        assert res.plan_time_ms >= 0.0
        assert res.visited_nodes > 0


def test_goal_in_obstacle_respects_snap_goal_to_free() -> None:
    rmap = RestaurantMap(
        width=4.0,
        height=4.0,
        resolution=0.1,
        walls=[Wall(x=2.0, y=1.5, w=1.0, h=1.0)],
    )
    grid = GlobalOccupancyGrid(rmap)
    start = Point2D(0.5, 2.0)
    blocked_goal = Point2D(2.5, 2.0)

    fail_res = plan_astar(grid, start, blocked_goal, snap_goal_to_free=False)
    assert fail_res.success is False
    assert fail_res.path == []
    assert fail_res.path_length == 0.0
    assert fail_res.goal_snapped is False

    ok_res = plan_astar(grid, start, blocked_goal, snap_goal_to_free=True)
    assert ok_res.success is True
    assert ok_res.goal_snapped is True
    assert len(ok_res.path) >= 2
    assert grid.is_world_point_free(ok_res.path[-1].x, ok_res.path[-1].y)


def test_corner_pinch_guard_blocks_diagonal_squeeze() -> None:
    # Construct a 1m x 1m grid with resolution 0.2m (5x5 cells) and inflation 0.
    # Place two walls touching diagonally at (2, 2):
    # - Wall 1 covers cell (r=2, c=1) -> x in [0.2, 0.4], y in [0.4, 0.6]
    # - Wall 2 covers cell (r=1, c=2) -> x in [0.4, 0.6], y in [0.2, 0.4]
    # Moving diagonally from (1, 1) to (2, 2) must be blocked by corner-pinch guard.
    rmap = RestaurantMap(
        width=1.0,
        height=1.0,
        resolution=0.2,
        walls=[
            Wall(x=0.22, y=0.42, w=0.16, h=0.16),
            Wall(x=0.42, y=0.22, w=0.16, h=0.16),
        ],
    )
    grid = GlobalOccupancyGrid(rmap, inflation_radius=0.0)
    assert grid.is_occupied(2, 1)
    assert grid.is_occupied(1, 2)
    assert grid.is_free(1, 1)
    assert grid.is_free(2, 2)

    res = plan_astar(grid, Point2D(0.3, 0.3), Point2D(0.5, 0.5))
    assert res.success is True
    # Direct diagonal (1,1) -> (2,2) is blocked; path must go around through (0,1)->... or (1,0)->...
    assert len(res.path) > 2


def test_plan_path_dispatch_and_invalid_algorithm() -> None:
    rmap = load_map("config/maps/default_map.json")
    grid = GlobalOccupancyGrid(rmap)
    start = _get_default_parking_start(rmap)
    goal = rmap.tables[0].service_waypoint

    res_enum_a = plan_path(grid, start, goal, PlannerType.ASTAR)
    res_str_a = plan_path(grid, start, goal, "A*")
    res_enum_d = plan_path(grid, start, goal, PlannerType.DIJKSTRA)
    res_str_d = plan_path(grid, start, goal, "Dijkstra")

    assert res_enum_a.algorithm == PlannerType.ASTAR
    assert res_str_a.algorithm == PlannerType.ASTAR
    assert res_enum_d.algorithm == PlannerType.DIJKSTRA
    assert res_str_d.algorithm == PlannerType.DIJKSTRA
    assert res_enum_a.path_length == pytest.approx(res_str_a.path_length, abs=1e-9)
    assert res_enum_d.path_length == pytest.approx(res_str_d.path_length, abs=1e-9)

    with pytest.raises(ValueError):
        plan_path(grid, start, goal, "RRT*")
