"""Unit tests for core.slam_mapper."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from core.lidar import Lidar2D
from core.map_io import load_map
from core.models import MenuItem, RestaurantMap, RobotState, Wall
from core.occupancy_grid import CELL_FREE, CELL_OCCUPIED, GlobalOccupancyGrid
from core.slam_mapper import CELL_UNKNOWN, SlamMapper, SlamMetrics
from core.task_scheduler import SimPhase, TaskScheduler


def _make_simple_room(width: float = 6.0, height: float = 6.0, res: float = 0.1) -> RestaurantMap:
    t = 0.2
    walls = [
        Wall(x=0.0, y=0.0, w=width, h=t),
        Wall(x=0.0, y=height - t, w=width, h=t),
        Wall(x=0.0, y=0.0, w=t, h=height),
        Wall(x=width - t, y=0.0, w=t, h=height),
    ]
    return RestaurantMap(width=width, height=height, resolution=res, walls=walls)


def test_initial_state_all_unknown() -> None:
    rmap = _make_simple_room()
    mapper = SlamMapper(rmap)
    assert mapper.coverage_pct == 0.0
    assert mapper.frontier_count == 0
    assert np.all(mapper.state_grid == CELL_UNKNOWN)
    assert np.all(mapper.log_odds == 0.0)


def test_update_marks_free_and_occupied() -> None:
    rmap = _make_simple_room()
    lidar = Lidar2D(rmap, num_rays=60, max_range=4.0, noise_std=0.0)
    mapper = SlamMapper(rmap)

    for _ in range(3):
        scan = lidar.scan(3.0, 3.0, 0.0, add_noise=False)
        est_x, est_y, est_theta = mapper.update(3.0, 3.0, 0.0, scan)
        assert (est_x, est_y, est_theta) == (3.0, 3.0, 0.0)

    assert mapper.coverage_pct > 0.0
    assert int(np.count_nonzero(mapper.state_grid == CELL_FREE)) > 0
    assert int(np.count_nonzero(mapper.state_grid == CELL_OCCUPIED)) > 0


def test_detect_frontiers_filters_tiny_clusters() -> None:
    rmap = _make_simple_room(width=4.0, height=4.0, res=0.1)
    mapper = SlamMapper(rmap, min_cluster_size=3)

    # Create a large 5x5 FREE block (surrounded by UNKNOWN -> big frontier).
    mapper.state_grid[10:15, 10:15] = CELL_FREE
    # Create an isolated 1-cell FREE pocket surrounded by OCCUPIED except 1 UNKNOWN edge.
    mapper.state_grid[30:33, 30:33] = CELL_OCCUPIED
    mapper.state_grid[31, 31] = CELL_FREE
    mapper.state_grid[31, 32] = CELL_UNKNOWN  # only 1 frontier cell (< min_cluster_size=3)

    clusters = mapper.detect_frontiers()
    assert len(clusters) == 1
    assert len(clusters[0]) >= 3
    assert mapper.frontier_count == 1


def test_next_frontier_goal_and_mark_unreachable() -> None:
    rmap = _make_simple_room(width=6.0, height=6.0, res=0.1)
    mapper = SlamMapper(rmap, min_cluster_size=3)

    # Two separated FREE patches near x=1.5 and x=4.5, connected by a FREE corridor.
    mapper.state_grid[25:35, 10:20] = CELL_FREE
    mapper.state_grid[28:32, 20:40] = CELL_FREE
    mapper.state_grid[25:35, 40:50] = CELL_FREE

    goal1, all_frontiers = mapper.next_frontier_goal(1.5, 3.0)
    assert goal1 is not None
    assert len(all_frontiers) >= 1

    mapper.mark_unreachable(goal1)
    assert len(mapper.visited_goals) == 1

    goal2, _ = mapper.next_frontier_goal(1.5, 3.0)
    if goal2 is not None:
        assert goal1.distance_to(goal2) > 0.5


def test_use_scan_matching_recovers_small_shift() -> None:
    rmap = _make_simple_room(width=6.0, height=6.0, res=0.1)
    lidar = Lidar2D(rmap, num_rays=120, max_range=5.0, noise_std=0.0)
    mapper = SlamMapper(rmap, use_scan_matching=True)

    true_x, true_y, true_theta = 3.0, 3.0, 0.0
    for _ in range(3):
        scan = lidar.scan(true_x, true_y, true_theta, add_noise=False)
        mapper.update(true_x, true_y, true_theta, scan)

    # Perturb the initial pose guess by +0.1 m in x.
    shifted_scan = lidar.scan(true_x, true_y, true_theta, add_noise=False)
    est_x, est_y, est_theta = mapper.update(true_x + 0.1, true_y, true_theta, shifted_scan)

    # Should not crash and should keep or improve pose alignment.
    err_before = math.hypot(0.1, 0.0)
    err_after = math.hypot(est_x - true_x, est_y - true_y)
    assert err_after <= err_before + 1e-6
    assert math.isfinite(est_theta)


def test_export_global_grid_inflates_and_blocks_unknown() -> None:
    rmap = _make_simple_room(width=4.0, height=4.0, res=0.1)
    mapper = SlamMapper(rmap)

    # Mark a free patch inside an otherwise UNKNOWN map.
    mapper.state_grid[10:30, 10:30] = CELL_FREE
    # Put a single occupied cell in the center.
    mapper.state_grid[20, 20] = CELL_OCCUPIED

    exported = mapper.export_global_grid(inflation_radius=0.25)
    assert isinstance(exported, GlobalOccupancyGrid)
    assert exported.grid.shape == (mapper.rows, mapper.cols)
    # UNKNOWN corner must be treated as OCCUPIED.
    assert exported.is_occupied(0, 0)
    # Center and immediate neighbors must be OCCUPIED due to inflation.
    assert exported.is_occupied(20, 20)
    assert exported.is_occupied(20, 22)
    # Far edge of the free patch (well away from unknown border & obstacle) stays FREE.
    assert exported.is_free(15, 15)


def test_compute_map_quality_bounds() -> None:
    rmap = _make_simple_room(width=6.0, height=6.0, res=0.1)
    gt = GlobalOccupancyGrid(rmap, inflation_radius=0.0)
    lidar = Lidar2D(rmap, num_rays=90, max_range=5.0, noise_std=0.0)
    mapper = SlamMapper(rmap)

    # Empty map quality handles zero division safely.
    empty_metrics = mapper.compute_map_quality(gt, elapsed_sec=0.0)
    assert isinstance(empty_metrics, SlamMetrics)
    assert empty_metrics.coverage_pct == 0.0
    assert empty_metrics.precision == 0.0
    assert empty_metrics.recall == 0.0
    assert empty_metrics.iou == 0.0

    for _ in range(3):
        scan = lidar.scan(3.0, 3.0, 0.0, add_noise=False)
        mapper.update(3.0, 3.0, 0.0, scan)

    metrics = mapper.compute_map_quality(gt, elapsed_sec=1.5)
    assert 0.0 <= metrics.coverage_pct <= 100.0
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.iou <= 1.0
    assert metrics.elapsed_sec == 1.5
    assert metrics.precision > 0.0
    assert metrics.recall > 0.0
    assert metrics.iou > 0.0


def _has_static_or_robot_collision(rmap: RestaurantMap, r1, r2) -> bool:
    """Return True if r1 overlaps any wall, table, chair, or r2."""
    r = r1.radius
    for wall in rmap.walls:
        x0, y0, x1, y1 = wall.bounds
        cx = min(max(r1.x, x0), x1)
        cy = min(max(r1.y, y0), y1)
        if math.hypot(r1.x - cx, r1.y - cy) < r - 1e-3:
            return True
    for table in rmap.tables:
        x0, y0, x1, y1 = table.bounds
        cx = min(max(r1.x, x0), x1)
        cy = min(max(r1.y, y0), y1)
        if math.hypot(r1.x - cx, r1.y - cy) < r - 1e-3:
            return True
        for chair in table.chairs:
            if math.hypot(r1.x - chair.x, r1.y - chair.y) < r + chair.r - 1e-3:
                return True
    return math.hypot(r1.x - r2.x, r1.y - r2.y) < r + r2.radius - 1e-3


def test_place_order_blocked_during_mapping_and_skip_restores_service() -> None:
    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    item = MenuItem(id="m1", name="Pho", category="Main", prep_time=5.0)
    scheduler = TaskScheduler(rmap, menu_items=[item], lidar_noise=False)
    r1 = scheduler.add_robot()
    assert r1 is not None

    scheduler.start_slam_mapping()
    assert scheduler.phase == SimPhase.MAPPING
    assert scheduler.place_order(rmap.tables[0].id, [item]) == []
    assert scheduler.orders == []

    scheduler.skip_slam_mapping()
    assert scheduler.phase == SimPhase.SERVICE
    assert scheduler.slam_mapper is None
    assert scheduler.global_grid is scheduler._ground_truth_grid
    assert r1.global_path == []


def test_vie_restaurant_slam_mapping_regression() -> None:
    rmap = load_map(Path("config/maps/vie_restaurant.json"))
    scheduler = TaskScheduler(rmap, lidar_noise=False, rng=np.random.default_rng(42))
    r1 = scheduler.add_robot()
    r2 = scheduler.add_robot()
    assert r1 is not None and r2 is not None

    scheduler.start_slam_mapping()
    assert scheduler.phase == SimPhase.MAPPING

    steps_run = 0
    collisions = 0
    for _ in range(1200):
        scheduler.step(0.05)
        steps_run += 1
        if _has_static_or_robot_collision(rmap, r1, r2):
            collisions += 1
        if scheduler.phase == SimPhase.SERVICE:
            break

    assert scheduler.slam_mapper is not None
    cov = scheduler.slam_mapper.coverage_pct
    print(f"\n[vie_restaurant SLAM] phase={scheduler.phase.value} steps={steps_run} coverage_pct={cov:.2f}% collisions={collisions}")
    assert collisions == 0, f"Detected {collisions} collisions during SLAM mapping"
    assert cov >= 30.0 or scheduler.phase == SimPhase.SERVICE, (
        f"SLAM stalled early: coverage={cov:.2f}% after {steps_run} steps"
    )
    if scheduler.phase == SimPhase.MAPPING:
        scheduler.skip_slam_mapping()
        assert scheduler.phase == SimPhase.SERVICE


def test_finish_slam_sends_explorer_back_to_parking() -> None:
    rmap = load_map(Path("config/maps/default_map.json"))
    scheduler = TaskScheduler(rmap, lidar_noise=False, rng=np.random.default_rng(7))
    r1 = scheduler.add_robot()
    r2 = scheduler.add_robot()
    assert r1 is not None and r2 is not None
    start_slot = r1.assigned_parking_slot
    assert start_slot is not None

    scheduler.start_slam_mapping()
    assert scheduler.phase == SimPhase.MAPPING

    for _ in range(80):
        scheduler.step(0.05)
        if scheduler.phase == SimPhase.SERVICE:
            break

    assert r1.position.distance_to(start_slot) > 0.25
    scheduler.finish_slam_mapping()

    assert scheduler.phase == SimPhase.SERVICE
    assert r1.state == RobotState.IDLE_IN_PARKING
    assert r1.assigned_parking_slot is not None
    assert bool(r1.global_path) is True

    dist_before = r1.position.distance_to(r1.assigned_parking_slot)
    collisions = 0
    for _ in range(40):
        scheduler.step(0.05)
        if _has_static_or_robot_collision(rmap, r1, r2):
            collisions += 1

    dist_after = r1.position.distance_to(r1.assigned_parking_slot)
    assert collisions == 0
    assert dist_after < dist_before
