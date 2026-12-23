"""Unit and micro-scenario tests for cooperative shared-belief detour replanning."""

from __future__ import annotations

import numpy as np

from core.cooperative_belief import CooperativeReplanConfig, SharedBeliefMap
from core.lidar import Lidar2D
from core.map_io import load_map
from core.menu_io import load_menu
from core.models import (
    Chair,
    KitchenZone,
    ParkingZone,
    PickupWaypoint,
    PlannerType,
    Point2D,
    RestaurantMap,
    RobotState,
    Table,
    Wall,
)
from core.occupancy_grid import GlobalOccupancyGrid
from core.task_scheduler import TaskScheduler


def _build_two_corridor_map() -> RestaurantMap:
    """Create a map with a short center corridor and a much longer outer detour."""
    walls = [
        Wall(0.0, 0.0, 14.0, 0.3),
        Wall(0.0, 9.7, 14.0, 0.3),
        Wall(0.0, 0.3, 0.3, 9.4),
        Wall(13.7, 0.3, 0.3, 9.4),
        # Central divider wall leaving a narrow short corridor around y in [4.3, 5.7]
        # and a far outer detour over the top (y > 8.2).
        Wall(5.5, 0.3, 3.0, 3.8),
        Wall(5.5, 5.9, 3.0, 2.3),
    ]
    tables = [
        Table(
            id=1,
            x=11.5,
            y=5.0,
            w=1.0,
            h=1.0,
            chairs=[Chair(11.5, 4.1, 0.2), Chair(11.5, 5.9, 0.2)],
            service_waypoint=Point2D(10.3, 5.0),
        )
    ]
    kitchen = KitchenZone(
        parking_zone=ParkingZone(0.6, 1.0, 3.5, 2.5),
        pickup_waypoints=[PickupWaypoint("P1", 2.0, 5.0)],
    )
    return RestaurantMap(
        width=14.0,
        height=10.0,
        resolution=0.1,
        walls=walls,
        kitchen=kitchen,
        tables=tables,
    )


def test_shared_belief_map_ray_tracing_and_freshness() -> None:
    rmap = _build_two_corridor_map()
    grid = GlobalOccupancyGrid(rmap)
    cfg = CooperativeReplanConfig(freshness_window_s=3.0, require_other_observer=True)
    belief = SharedBeliefMap(grid, cfg)
    lidar = Lidar2D(rmap)

    blocked = Point2D(7.0, 5.0)
    belief.record_blocked_zone(blocked.x, blocked.y, sim_time=1.0, observer_id="R1")

    # Initially no clearance observation exists.
    ok, _ = belief.has_fresh_clearance([blocked], sim_time=1.5, exclude_observer_id="R1")
    assert ok is False

    # Same observer (R1) scanning the corridor must NOT self-clear when require_other_observer=True.
    scan_r1 = lidar.scan(5.2, 5.0, 0.0, add_noise=False)
    belief.update_from_scan(scan_r1, sim_time=1.6, observer_id="R1")
    ok, _ = belief.has_fresh_clearance([blocked], sim_time=1.7, exclude_observer_id="R1")
    assert ok is False

    # Another robot (R3) scanning while R2 stands AT (7.0, 5.0) must NOT mark blocked cell free.
    class _Blocker:
        x = 7.0
        y = 5.0
        radius = 0.25

    scan_r3_blocked = lidar.scan(5.2, 5.0, 0.0, other_robots=[_Blocker()], add_noise=False)
    belief.update_from_scan(scan_r3_blocked, sim_time=2.0, observer_id="R3")
    ok, _ = belief.has_fresh_clearance([blocked], sim_time=2.1, exclude_observer_id="R1")
    assert ok is False

    # Once R2 leaves, R3 scans the empty corridor -> cell becomes freshly clear for R1.
    scan_r3_clear = lidar.scan(5.2, 5.0, 0.0, add_noise=False)
    belief.update_from_scan(scan_r3_clear, sim_time=2.5, observer_id="R3")
    ok, staleness = belief.has_fresh_clearance([blocked], sim_time=3.0, exclude_observer_id="R1")
    assert ok is True
    assert 0.0 <= staleness < 0.3

    # Even if R1 scans afterwards, R3's cooperative clearance stays visible until stale.
    belief.update_from_scan(scan_r1, sim_time=3.1, observer_id="R1")
    ok, _ = belief.has_fresh_clearance([blocked], sim_time=3.2, exclude_observer_id="R1")
    assert ok is True

    # After freshness_window_s expires, clearance is rejected as stale.
    ok, staleness = belief.has_fresh_clearance([blocked], sim_time=6.0, exclude_observer_id="R1")
    assert ok is False
    assert staleness == 1.0


def test_cooperative_shortcut_switches_when_cleared_and_rejects_near_goal() -> None:
    rmap = _build_two_corridor_map()
    cfg = CooperativeReplanConfig(
        min_detour_ratio=1.20,
        min_detour_excess_m=1.2,
        min_saving_m=0.8,
        min_saving_ratio=0.12,
        switch_penalty_m=0.5,
        heading_turn_penalty_m=0.3,
        staleness_risk_penalty_m=0.5,
        eval_cooldown_s=1.0,
    )
    sched = TaskScheduler(
        rmap,
        menu_items=[],
        lidar_noise=False,
        enable_traffic_cost=False,
        enable_cooperative_replan=True,
        cooperative_replan_config=cfg,
    )
    r1 = sched.add_robot(PlannerType.ASTAR)
    r3 = sched.add_robot(PlannerType.ASTAR)
    assert r1 is not None and r3 is not None and sched.belief_map is not None

    # R1 is committed to a long detour over the top wall (y=9.0) heading to table 1 (10.3, 5.0).
    r1.state = RobotState.MOVING_TO_TABLE_ORDER
    r1.target_table_id = 1
    r1.x, r1.y, r1.theta = 4.6, 5.2, 0.9
    r1.global_path = [
        Point2D(4.6, 5.2),
        Point2D(4.6, 8.9),
        Point2D(9.2, 8.9),
        Point2D(10.3, 8.9),
        Point2D(10.3, 5.0),
    ]
    blocked = Point2D(7.0, 5.0)
    sched.sim_time = 2.0
    sched.belief_map.record_blocked_zone(blocked.x, blocked.y, sched.sim_time, r1.id)
    r1.detour_blocked_points = [blocked]

    # Without any other robot scanning it free, R1 must keep the detour.
    sched.sim_time = 3.0
    assert sched._try_cooperative_shortcut(r1) is False
    assert sched.shortcut_switches == 0

    # R3 drives near the center corridor and scans it empty.
    r3.x, r3.y, r3.theta = 5.0, 5.0, 0.0
    scan_r3 = sched.lidar.scan(r3.x, r3.y, r3.theta, add_noise=False)
    sched.belief_map.update_from_scan(scan_r3, sim_time=3.1, observer_id=r3.id)

    sched.sim_time = 3.2
    switched = sched._try_cooperative_shortcut(r1)
    assert switched is True
    assert sched.shortcut_switches == 1
    assert sched.shortcut_total_saved_m > 1.0
    # New path goes through the short center corridor (y near 5.0) instead of y=8.9.
    assert max(pt.y for pt in r1.global_path) < 7.0

    # Hysteresis rejection: when R1 is already near the end of its detour, reject switching.
    r1.x, r1.y, r1.theta = 9.8, 5.8, -1.5
    r1.global_path = [Point2D(9.8, 5.8), Point2D(10.3, 5.0)]
    r1.detour_blocked_points = [blocked]
    r1.last_shortcut_eval_time = -1e9
    sched.sim_time = 4.5
    assert sched._try_cooperative_shortcut(r1) is False
    assert sched.shortcut_switches == 1


def test_cooperative_replan_max_switches_prevents_thrashing() -> None:
    rmap = _build_two_corridor_map()
    cfg = CooperativeReplanConfig(max_switches_per_task=1, eval_cooldown_s=0.0)
    sched = TaskScheduler(
        rmap,
        menu_items=[],
        lidar_noise=False,
        enable_traffic_cost=False,
        enable_cooperative_replan=True,
        cooperative_replan_config=cfg,
    )
    r1 = sched.add_robot()
    assert r1 is not None and sched.belief_map is not None
    r1.state = RobotState.MOVING_TO_TABLE_ORDER
    r1.target_table_id = 1
    r1.x, r1.y = 4.6, 5.2
    r1.global_path = [Point2D(4.6, 5.2), Point2D(4.6, 8.9), Point2D(10.3, 8.9), Point2D(10.3, 5.0)]
    r1.detour_blocked_points = [Point2D(7.0, 5.0)]
    r1.shortcut_switch_count = 1
    sched.belief_map.update_from_traversal(7.0, 5.0, 0.5, sim_time=1.0, observer_id="R3")

    sched.sim_time = 1.2
    assert sched._try_cooperative_shortcut(r1) is False
    assert sched.shortcut_evals == 0


def test_default_flag_off_keeps_zero_overhead_and_determinism() -> None:
    rmap = load_map("config/maps/default_map.json")
    menu = load_menu("config/menu.json")
    s1 = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(123))
    s2 = TaskScheduler(
        rmap,
        menu,
        lidar_noise=False,
        enable_cooperative_replan=False,
        rng=np.random.default_rng(123),
    )
    assert s1.belief_map is None
    assert s2.belief_map is None
    for s in (s1, s2):
        s.add_robot()
        s.add_robot()
        s.place_random_order(1, min_dishes=2, max_dishes=2, spawn_customer_if_empty=False)
    for _ in range(100):
        s1.step(0.05)
        s2.step(0.05)
    assert [(r.x, r.y) for r in s1.robots] == [(r.x, r.y) for r in s2.robots]
