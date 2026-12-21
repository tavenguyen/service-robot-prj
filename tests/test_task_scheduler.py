"""Tests for multi-robot task scheduler, kitchen coordination, and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.map_io import load_map
from core.menu_io import load_menu
from core.models import (
    MAX_SERVICE_DISTANCE,
    PARKING_SLOT_SPACING,
    ROBOT_TRAY_CAPACITY,
    SIM_DT,
    STUCK_MAX_REPLANS_BEFORE_RECOVERY,
    STUCK_PROGRESS_DIST,
    STUCK_RECOVERY_DURATION,
    STUCK_TIMEOUT,
    WAYPOINT_BLOCKED_RADIUS,
    DishStatus,
    MenuItem,
    Person,
    PersonState,
    PlannerType,
    Point2D,
    RobotState,
)
from core.omni_robot import ManualKeyInput
from core.task_scheduler import (
    PARKING_ARRIVAL_RADIUS,
    WAYPOINT_ARRIVAL_RADIUS,
    TaskScheduler,
    order_tables_nearest_neighbor,
)


def _fast_dish(item_id: str = "fast", prep_time: float = 0.5) -> MenuItem:
    return MenuItem(id=item_id, name=f"Dish {item_id}", category="Test", prep_time=prep_time)


def _make_scheduler(*, seed: int = 42, lidar_noise: bool = False) -> TaskScheduler:
    rmap = load_map("config/maps/default_map.json")
    menu = load_menu("config/menu.json")
    return TaskScheduler(
        rmap,
        menu,
        lidar_noise=lidar_noise,
        rng=np.random.default_rng(seed),
    )


def _run_until(scheduler: TaskScheduler, predicate, *, max_seconds: float = 120.0) -> float:
    steps = int(math.ceil(max_seconds / SIM_DT))
    for _ in range(steps):
        if predicate():
            return scheduler.sim_time
        scheduler.step(SIM_DT)
    raise AssertionError(f"Condition not met within {max_seconds}s (sim_time={scheduler.sim_time:.2f}s)")


def test_kitchen_two_zone_nmax_and_waiting_pickup_slot_promotion() -> None:
    sched = _make_scheduler()
    assert sched.n_max >= 3
    assert len(sched.parking_slots) == sched.n_max

    # Verify parking slot spacing >= 0.65m and all slots are in free grid space.
    for i, s1 in enumerate(sched.parking_slots):
        assert sched.global_grid.is_world_point_free(s1.x, s1.y)
        for s2 in sched.parking_slots[i + 1 :]:
            assert s1.distance_to(s2) >= PARKING_SLOT_SPACING - 1e-6

    robots = []
    while sched.can_add_robot:
        r = sched.add_robot()
        assert r is not None
        robots.append(r)

    assert len(robots) == sched.n_max
    assert not sched.can_add_robot
    assert sched.add_robot() is None
    assert len(sched.reserved_slots) == sched.n_max
    assert len(set(sched.reserved_slots.keys())) == sched.n_max
    assert len(set(sched.reserved_slots.values())) == sched.n_max

    # Trim down to 3 robots to test 3 robots returning to 2 pickup waypoints.
    for r in robots[3:]:
        assert sched.remove_robot(r.id)
    assert len(sched.robots) == 3

    # Put all 3 robots into RETURNING_TO_PICKUP simultaneously.
    for r in sched.robots:
        sched._release_parking_slot(r.id)
        r.assigned_parking_slot = None
        r.state = RobotState.RETURNING_TO_PICKUP

    sched.step(SIM_DT)

    at_counter = [r for r in sched.robots if r.state == RobotState.AT_PICKUP_COUNTER]
    waiting = [r for r in sched.robots if r.state == RobotState.WAITING_PICKUP_SLOT]
    assert len(at_counter) == 2
    assert len(waiting) == 1
    assert len(sched.reserved_waypoints) == 2
    assert waiting[0].assigned_parking_slot is not None
    assert waiting[0].id in sched.reserved_slots.values()

    # When one counter robot finishes at pickup (empty tray/orders -> IDLE_IN_PARKING),
    # waiting robot is promoted to AT_PICKUP_COUNTER and releases its parking slot.
    wp_id = at_counter[0].assigned_pickup_id
    assert wp_id is not None
    wp = next(w for w in sched.rmap.kitchen.pickup_waypoints if w.id == wp_id)
    at_counter[0].x = wp.x
    at_counter[0].y = wp.y
    sched.step(SIM_DT)
    assert at_counter[0].state == RobotState.IDLE_IN_PARKING

    sched.step(SIM_DT)
    assert waiting[0].state == RobotState.AT_PICKUP_COUNTER
    assert waiting[0].assigned_pickup_id == wp_id
    assert waiting[0].id not in sched.reserved_slots.values()


def test_order_tables_nearest_neighbor_and_fifo_3_loading() -> None:
    sched = _make_scheduler()
    tables_by_id = {t.id: t for t in sched.rmap.tables}

    # Deduplication, unknown ID filtering, and greedy nearest-neighbor ordering.
    start = Point2D(4.8, 12.2)
    ordered = order_tables_nearest_neighbor(start, [8, 1, 999, 5, 1, 2], tables_by_id)
    assert len(ordered) == 4
    assert set(ordered) == {1, 2, 5, 8}
    assert ordered[0] == 1  # Table 1 is closest to (4.8, 12.2)
    # From Table 1 (6.4, 10.5), Table 2 (9.6, 10.5) is closer than Table 5 (6.4, 5.5).
    assert ordered[1] == 2

    # Test FIFO-3 loading at pickup counter.
    r = sched.add_robot()
    assert r is not None
    orders = sched.place_order(
        1,
        [_fast_dish(f"d{i}", 0.1) for i in range(5)],
        spawn_customer_if_empty=False,
    )
    for o in orders:
        o.status = DishStatus.READY_FOR_DELIVERY
        sched.ready_queue.append(o.id)

    wp = sched.rmap.kitchen.pickup_waypoints[0]
    sched._release_parking_slot(r.id)
    r.assigned_parking_slot = None
    sched.reserved_waypoints[wp.id] = r.id
    r.assigned_pickup_id = wp.id
    r.state = RobotState.AT_PICKUP_COUNTER
    r.x = wp.x
    r.y = wp.y

    sched.step(SIM_DT)

    assert r.state == RobotState.DELIVERING_FOOD
    assert len(r.tray) == ROBOT_TRAY_CAPACITY
    assert [o.id for o in r.tray] == [orders[0].id, orders[1].id, orders[2].id]
    assert all(o.status == DishStatus.IN_TRANSIT and o.assigned_robot_id == r.id for o in r.tray)
    assert list(sched.ready_queue) == [orders[3].id, orders[4].id]


def test_full_end_to_end_multi_robot_delivery_on_default_map() -> None:
    sched = _make_scheduler(seed=7)
    for _ in range(3):
        assert sched.add_robot(PlannerType.ASTAR) is not None

    # Table 1 orders 4 dishes (>3 tray capacity), Table 5 orders 2 dishes.
    t1_orders = sched.place_order(
        1,
        [_fast_dish(f"t1_{i}", 0.5) for i in range(4)],
        spawn_customer_if_empty=False,
    )
    t5_orders = sched.place_order(
        5,
        [_fast_dish(f"t5_{i}", 0.5) for i in range(2)],
        spawn_customer_if_empty=False,
    )
    all_orders = [*t1_orders, *t5_orders]

    _run_until(
        sched,
        lambda: (
            all(o.status == DishStatus.DELIVERED for o in all_orders)
            and all(
                r.state == RobotState.IDLE_IN_PARKING
                and r.assigned_parking_slot is not None
                and r.position.distance_to(r.assigned_parking_slot) <= PARKING_ARRIVAL_RADIUS
                for r in sched.robots
            )
        ),
        max_seconds=90.0,
    )

    assert len(sched.active_orders()) == 0
    assert len(sched.ready_queue) == 0
    assert len(sched.collected_orders) == 0
    assert len(sched.table_order_robot) == 0
    assert len(sched.reserved_waypoints) == 0
    assert len(sched.reserved_slots) == 3
    assert all(len(r.tray) == 0 for r in sched.robots)


def test_edge_case_1_order_accumulation_while_pending_and_taking_order() -> None:
    sched = _make_scheduler()
    r = sched.add_robot()
    assert r is not None

    d1 = sched.place_order(1, [_fast_dish("d1", 1.0)], spawn_customer_if_empty=False)
    sched.step(SIM_DT)
    assert r.state == RobotState.MOVING_TO_TABLE_ORDER

    # Add dish while robot is en route (PENDING_PICKUP).
    d2 = sched.place_order(1, [_fast_dish("d2", 1.0)], spawn_customer_if_empty=False)

    # Wait until robot reaches Table 1 and enters TAKING_ORDER.
    _run_until(sched, lambda: r.state == RobotState.TAKING_ORDER, max_seconds=20.0)

    # Add dish while robot is in TAKING_ORDER.
    d3 = sched.place_order(1, [_fast_dish("d3", 1.0)], spawn_customer_if_empty=False)

    # Wait until TAKING_ORDER finishes.
    _run_until(sched, lambda: r.state != RobotState.TAKING_ORDER, max_seconds=5.0)

    collected_ids = {o.id for o in sched.collected_orders.get(r.id, [])}
    assert collected_ids == {d1[0].id, d2[0].id, d3[0].id}
    assert all(o.status == DishStatus.ORDER_COLLECTED for o in [*d1, *d2, *d3])


def test_edge_case_2_table_ordering_five_dishes_exceeds_tray_capacity() -> None:
    sched = _make_scheduler(seed=11)
    for _ in range(2):
        sched.add_robot()

    five_orders = sched.place_order(
        2,
        [_fast_dish(f"m{i}", 0.5) for i in range(5)],
        spawn_customer_if_empty=False,
    )

    _run_until(
        sched,
        lambda: all(o.status == DishStatus.DELIVERED for o in five_orders),
        max_seconds=90.0,
    )
    assert all(len(r.tray) == 0 for r in sched.robots)


def test_edge_case_3_person_blocking_service_waypoint_triggers_fallback_service() -> None:
    sched = _make_scheduler()
    r = sched.add_robot()
    assert r is not None

    table = next(t for t in sched.rmap.tables if t.id == 1)
    wp = table.service_waypoint
    # Place a stationary non-roaming person directly on the service_waypoint center.
    blocker = Person(
        id="BLOCKER",
        x=wp.x,
        y=wp.y,
        state=PersonState.ENTERING,
        is_roaming=False,
        speed=0.0,
        path=[wp],
    )
    sched.roaming_people.append(blocker)
    # Keep blocker stationary by overriding speed/is_roaming=False while still dynamic obstacle.
    assert blocker.is_dynamic_obstacle

    sched.place_order(1, [_fast_dish("blocked_dish", 1.0)], spawn_customer_if_empty=False)

    # Wait until robot gets within WAYPOINT_BLOCKED_RADIUS and triggers TAKING_ORDER via timeout.
    _run_until(sched, lambda: r.state == RobotState.TAKING_ORDER, max_seconds=45.0)
    assert r.position.distance_to(wp) <= WAYPOINT_BLOCKED_RADIUS + 0.05
    assert math.hypot(r.x - table.x, r.y - table.y) <= MAX_SERVICE_DISTANCE + 0.15


def test_edge_case_4_remove_robot_requeues_phase_1_and_phase_2() -> None:
    sched = _make_scheduler()
    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    # Phase 1: r1 has ORDER_COLLECTED dishes and table_order_robot mapping.
    p1_orders = sched.place_order(1, [_fast_dish("p1", 1.0)], spawn_customer_if_empty=False)
    p1_orders[0].status = DishStatus.ORDER_COLLECTED
    p1_orders[0].assigned_robot_id = r1.id
    sched.collected_orders[r1.id] = [p1_orders[0]]
    sched.table_order_robot[1] = r1.id
    sched.reserved_waypoints["P1"] = r1.id

    assert sched.remove_robot(r1.id)
    assert p1_orders[0].status == DishStatus.PENDING_PICKUP
    assert p1_orders[0].assigned_robot_id is None
    assert 1 not in sched.table_order_robot
    assert "P1" not in sched.reserved_waypoints
    assert r1.id not in sched.collected_orders

    # Phase 2: r2 has IN_TRANSIT dishes on tray.
    p2_orders = sched.place_order(2, [_fast_dish("p2", 1.0)], spawn_customer_if_empty=False)
    p2_orders[0].status = DishStatus.IN_TRANSIT
    p2_orders[0].assigned_robot_id = r2.id
    r2.tray.append(p2_orders[0])
    r2.state = RobotState.DELIVERING_FOOD

    assert sched.remove_robot(r2.id)
    assert p2_orders[0].status == DishStatus.READY_FOR_DELIVERY
    assert p2_orders[0].assigned_robot_id is None
    assert p2_orders[0].id in sched.ready_queue


def test_edge_case_5_manual_override_and_midflight_planner_switch() -> None:
    sched = _make_scheduler()
    r = sched.add_robot(PlannerType.ASTAR)
    assert r is not None

    orders = sched.place_order(3, [_fast_dish("d3", 1.0)], spawn_customer_if_empty=False)
    sched.step(SIM_DT)
    assert r.state == RobotState.MOVING_TO_TABLE_ORDER
    assert len(r.global_path) > 0

    # Switch planner mid-flight A* -> Dijkstra.
    plan_res = sched.set_robot_planner(r.id, PlannerType.DIJKSTRA)
    assert plan_res is not None
    assert plan_res.success
    assert r.planner_type == PlannerType.DIJKSTRA
    assert plan_res.algorithm == PlannerType.DIJKSTRA

    # Enter Manual mode: freezes prev_state, tray, timers; manual inputs move robot.
    r.tray.append(orders[0])
    r.service_timer = 1.25
    sched.set_robot_manual_mode(r.id, True)
    assert r.state == RobotState.MANUAL_OVERRIDE
    assert r.prev_state == RobotState.MOVING_TO_TABLE_ORDER

    x_before = r.x
    for _ in range(5):
        sched.step(SIM_DT, manual_inputs={r.id: ManualKeyInput(w=True)})
    assert r.x > x_before
    assert r.service_timer == pytest.approx(1.25)
    assert len(r.tray) == 1

    # Move robot inside an inflated obstacle zone near a wall and exit Manual -> Auto.
    r.x = 0.45
    r.y = 5.0
    assert not sched.global_grid.is_world_point_free(r.x, r.y)
    sched.set_robot_manual_mode(r.id, False)
    assert r.state == RobotState.MOVING_TO_TABLE_ORDER
    assert r.prev_state is None
    assert len(r.global_path) > 0


def test_customer_flow_lifecycle_hybrid_trigger_pause_and_reset() -> None:
    sched = _make_scheduler(seed=21)
    r = sched.add_robot()
    assert r is not None

    # Hybrid trigger: placing order on empty table spawns customer group and defers order
    # until all customers are seated.
    created = sched.place_order(1, [_fast_dish("soup", 0.5)], spawn_customer_if_empty=True)
    assert created == []
    assert sched.customer_flow.is_table_occupied(1)
    group = next(iter(sched.customer_flow.groups.values()))
    group.eating_time = 1.0
    group.remaining_eating_time = 1.0

    # Pause freezes sim_time, timers, and positions.
    sched.pause()
    t_paused = sched.sim_time
    rx_paused = r.x
    sched.step(SIM_DT)
    assert sched.sim_time == t_paused
    assert r.x == rx_paused
    sched.resume()

    # Wait until customers sit down and deferred order is created.
    _run_until(sched, lambda: len(sched.orders) == 1, max_seconds=40.0)
    orders = list(sched.orders)

    # Wait until all dishes are DELIVERED -> group enters EATING only after 100% DELIVERED.
    _run_until(
        sched,
        lambda: all(o.status == DishStatus.DELIVERED for o in orders),
        max_seconds=40.0,
    )
    _run_until(
        sched,
        lambda: all(m.state == PersonState.EATING for m in group.members) and not group.pending_spawns,
        max_seconds=30.0,
    )

    # Wait until group finishes eating, exits, and frees table 1.
    _run_until(sched, lambda: not sched.customer_flow.is_table_occupied(1), max_seconds=40.0)
    assert all(m.state == PersonState.EXITED for m in group.members)

    # Test reset() cleans everything up.
    sched.set_roaming_people_count(3)
    sched.place_order(2, [_fast_dish("tea", 1.0)], spawn_customer_if_empty=True)
    sched.step(SIM_DT)
    sched.reset()

    assert sched.sim_time == 0.0
    assert len(sched.orders) == 0
    assert len(sched.ready_queue) == 0
    assert len(sched.collected_orders) == 0
    assert len(sched.table_order_robot) == 0
    assert len(sched.roaming_people) == 0
    assert len(sched.customer_flow.active_people()) == 0
    assert len(sched.reserved_waypoints) == 0
    assert len(sched.reserved_slots) == 1
    assert r.state == RobotState.IDLE_IN_PARKING
    assert r.total_distance == 0.0
    assert r.assigned_parking_slot is not None
    assert r.position.distance_to(r.assigned_parking_slot) <= WAYPOINT_ARRIVAL_RADIUS


def test_crowded_parking_20_robots_exit_without_deadlock_on_vie_restaurant() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(11))
    for _ in range(20):
        assert sched.add_robot() is not None

    # Place orders for 4 different tables so multiple robots must exit the crowded 35-slot parking zone.
    orders = []
    for tid in (18, 21, 16, 25):
        orders.extend(sched.place_order(tid, [menu[0], menu[1]], spawn_customer_if_empty=False))

    for _ in range(1800):
        sched.step(SIM_DT)
        if all(o.status == DishStatus.DELIVERED for o in orders):
            break

    assert all(o.status == DishStatus.DELIVERED for o in orders)
    for r in sched.robots:
        assert r.last_safety_brake is None or not r.last_safety_brake.emergency_stop


def test_stuck_detector_triggers_replan_after_timeout() -> None:
    sched = _make_scheduler(seed=101)
    r = sched.add_robot()
    assert r is not None
    r.state = RobotState.MOVING_TO_TABLE_ORDER
    r.target_table_id = sched.rmap.tables[0].id

    assert not sched._update_stuck_detector(r, 0.5)
    assert r.stuck_replan_count == 0

    # Small jitter below STUCK_PROGRESS_DIST should accumulate stuck_timer.
    r.x += STUCK_PROGRESS_DIST * 0.25
    assert not sched._update_stuck_detector(r, STUCK_TIMEOUT - 0.1)
    assert r.stuck_replan_count == 0

    assert sched._update_stuck_detector(r, 0.2)
    assert r.stuck_replan_count == 1
    assert r.stuck_timer == 0.0


def test_stuck_detector_resets_when_robot_progresses() -> None:
    sched = _make_scheduler(seed=102)
    r = sched.add_robot()
    assert r is not None
    assert not sched._update_stuck_detector(r, 0.1)
    assert not sched._update_stuck_detector(r, STUCK_TIMEOUT * 0.8)
    r.stuck_replan_count = 1

    # Moving >= STUCK_PROGRESS_DIST resets timer and replan counter.
    r.x += STUCK_PROGRESS_DIST + 0.02
    assert not sched._update_stuck_detector(r, 0.1)
    assert r.stuck_timer == 0.0
    assert r.stuck_replan_count == 0


def test_planning_grid_includes_stalled_moving_robot() -> None:
    sched = _make_scheduler(seed=103)
    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    r1.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.x, r2.y = 8.0, 7.0
    r2.vx, r2.vy = 0.0, 0.0

    grid = sched._planning_grid_for(r1)
    assert not grid.is_world_point_free(r2.x, r2.y)


def test_stuck_recovery_activates_after_repeated_replans(monkeypatch: pytest.MonkeyPatch) -> None:
    sched = _make_scheduler(seed=104)
    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    # r2 has lower priority than r1 (DELIVERING_FOOD > MOVING_TO_TABLE_ORDER) and is right in front.
    r1.state = RobotState.DELIVERING_FOOD
    r1.x, r1.y = 8.0, 7.0
    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.target_table_id = sched.rmap.tables[0].id
    r2.x, r2.y, r2.theta = 7.2, 7.0, 0.0
    r2.global_path = [Point2D(7.2, 7.0), Point2D(10.0, 7.0)]

    # Force DWA to command zero velocity so r2 stays stalled until recovery activates.
    class _ZeroDWA:
        vx_body = 0.0
        vy_body = 0.0
        omega = 0.0

    monkeypatch.setattr(sched.dwa_planner, "compute_velocity", lambda *a, **kw: _ZeroDWA())

    steps_needed = int(math.ceil((STUCK_TIMEOUT * STUCK_MAX_REPLANS_BEFORE_RECOVERY) / SIM_DT)) + 5
    for _ in range(steps_needed):
        sched.step(SIM_DT)
        if r2.recovery_timer > 0.0:
            break

    assert r2.stuck_replan_count >= STUCK_MAX_REPLANS_BEFORE_RECOVERY
    assert 0.0 < r2.recovery_timer <= STUCK_RECOVERY_DURATION
    vx_rec, vy_rec, _ = sched._compute_stuck_recovery_velocity(r2, [r1])
    assert math.hypot(vx_rec, vy_rec) > 0.0
    assert vx_rec < 0.0


def test_parking_allocation_fills_deepest_slots_first() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(201))

    robots = [sched.add_robot() for _ in range(5)]
    assert all(r is not None for r in robots)

    # First 5 robots must fill the deepest BACK row (y=13.25) across all columns,
    # keeping the doorway row (y=10.55) completely open.
    allocated_ys = [round(sched.parking_slots[idx].y, 2) for idx in sched.reserved_slots]
    assert all(y == 13.25 for y in allocated_ys)
    for idx, slot in enumerate(sched.parking_slots):
        if round(slot.y, 2) == 10.55:
            assert idx not in sched.reserved_slots

    # Release the deepest corner slot and verify a returning robot reclaims it first.
    deepest_idx = max(
        sched.reserved_slots.keys(),
        key=lambda i: (round(sched.parking_slots[i].y, 2), sched.parking_slots[i].x),
    )
    deepest_robot_id = sched.reserved_slots[deepest_idx]
    sched._release_parking_slot(deepest_robot_id)
    reclaimed = sched._allocate_parking_slot(deepest_robot_id)
    assert reclaimed == sched.parking_slots[deepest_idx]


def test_reallocate_parking_slot_prefers_deepest_reachable_over_doorway() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(212))

    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    blocked_slot = r1.assigned_parking_slot
    assert blocked_slot is not None
    r1.x, r1.y = 14.5, 9.2
    r2.x, r2.y = blocked_slot.x, blocked_slot.y
    r1.global_path = [Point2D(14.5, 9.2), blocked_slot]

    new_slot = sched._reallocate_parking_slot_if_blocked(r1, force_switch=True)
    assert new_slot is not None
    assert new_slot != blocked_slot
    # Must pick another back-row slot (y=13.25), NOT jump to doorway row (y=10.55).
    assert round(new_slot.y, 2) == 13.25


def test_dispatch_avoids_start_snapped_interior_robot() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(213))

    r_in = sched.add_robot()
    r_out = sched.add_robot()
    b1 = sched.add_robot()
    b2 = sched.add_robot()
    assert all(r is not None for r in (r_in, r_out, b1, b2))
    assert r_in is not None and r_out is not None and b1 is not None and b2 is not None

    # Trap r_in inside the inflation halos of b1/b2 so A* must snap r_in's start.
    r_in.x, r_in.y = 16.5, 11.45
    b1.x, b1.y = 16.5, 10.95
    b2.x, b2.y = 16.5, 11.95
    # r_out stands cleanly just outside the parking doorway.
    r_out.x, r_out.y = 15.6, 9.5

    target = Point2D(13.0, 9.5)
    chosen, plan = sched._select_unblocked_idle_robot([r_in, r_out], target)
    assert chosen.id == r_out.id
    assert plan is not None and plan.success and not plan.start_snapped


def test_traffic_cost_map_penalties_are_scaled_and_capped() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(214))

    r1 = sched.add_robot()
    r2 = sched.add_robot()
    r_parked = sched.add_robot()
    assert r1 is not None and r2 is not None and r_parked is not None

    # Active robot in the middle aisle with a dense overlapping path.
    r1.state = RobotState.DELIVERING_FOOD
    r1.x, r1.y = 9.1, 5.0
    r1.global_path = [Point2D(9.1, 8.0 - 0.1 * k) for k in range(60)]

    # Parked robot inside the parking bay must be ignored in soft traffic cost.
    r_parked.state = RobotState.IDLE_IN_PARKING
    r_parked.x, r_parked.y = 18.3, 13.25
    r_parked.global_path = []

    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.x, r2.y = 9.1, 8.5
    target = Point2D(9.1, 1.0)
    cost_map = sched._build_traffic_cost_map(r2, target)
    assert cost_map is not None
    assert float(cost_map.max()) <= 0.25 + 1e-6

    # Start and goal neighborhoods must be cleared to 0.0.
    s_rc = sched.global_grid.world_to_grid(r2.x, r2.y)
    g_rc = sched.global_grid.world_to_grid(target.x, target.y)
    p_rc = sched.global_grid.world_to_grid(r_parked.x, r_parked.y)
    assert s_rc is not None and g_rc is not None and p_rc is not None
    assert float(cost_map[s_rc[0], s_rc[1]]) == 0.0
    assert float(cost_map[g_rc[0], g_rc[1]]) == 0.0
    assert float(cost_map[p_rc[0], p_rc[1]]) == 0.0


def test_dispatch_selects_outermost_robot_with_shortest_actual_path() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(202))

    # r_inner is closer to target in Euclidean distance, but behind a wall (y=12.6, x=17.5).
    # r_outer is outside in the hallway (x=14.5, y=9.2) with a much shorter actual A* path.
    r_inner = sched.add_robot()
    r_outer = sched.add_robot()
    assert r_inner is not None and r_outer is not None

    r_inner.x, r_inner.y = 17.5, 12.6
    r_outer.x, r_outer.y = 14.5, 9.2

    target = Point2D(13.0, 9.5)
    chosen, plan = sched._select_unblocked_idle_robot([r_inner, r_outer], target)
    assert chosen.id == r_outer.id
    assert plan is not None and plan.success


def test_robot_switches_parking_slot_when_target_slot_is_blocked() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(203))

    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    # Move r1 outside parking and let r2 physically stand on r1's assigned slot.
    blocked_slot = r1.assigned_parking_slot
    assert blocked_slot is not None
    r1.x, r1.y = 14.5, 9.2
    r2.x, r2.y = blocked_slot.x, blocked_slot.y
    r1.global_path = [Point2D(14.5, 9.2), blocked_slot]

    assert sched._is_parking_slot_blocked(r1, blocked_slot)
    new_slot = sched._reallocate_parking_slot_if_blocked(r1, force_switch=True)
    assert new_slot is not None
    assert new_slot != blocked_slot
    assert not sched._is_parking_slot_blocked(r1, new_slot)


def test_crowded_parking_20_robots_return_without_piling_up() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(204))

    robots = [sched.add_robot() for _ in range(20)]
    assert all(r is not None for r in robots)
    # Verify all 20 robots hold distinct reserved slots and can be replanned cleanly.
    assert len(set(sched.reserved_slots.keys())) == 20
    for r in sched.robots:
        assert r.assigned_parking_slot is not None
        res = sched._replan_for_current_state(r)
        assert res is None or res.success


def test_stuck_recovery_prefers_open_direction_away_from_wall_and_blocker() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(205))

    # Place r2 near the bottom-left wall/T3 corner with r1 blocking above-right.
    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    r1.state = RobotState.DELIVERING_FOOD
    r1.x, r1.y = 3.0, 2.2
    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.x, r2.y, r2.theta = 2.6, 1.8, 0.0
    r2.update_perception(sched.lidar, other_robots=[r1], add_noise=False)

    vx_rec, vy_rec, _ = sched._compute_stuck_recovery_velocity(r2, [r1])
    assert math.hypot(vx_rec, vy_rec) > 0.3
    # Should move away from r1 (3.0, 2.2), not toward r1.
    assert vx_rec <= 0.0 or vy_rec <= 0.0


def test_35_robots_full_parking_bay_maneuver_without_deadlock() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(206))

    # Fill all parking slots and dispatch orders so robots exit and re-enter full bay.
    for _ in range(sched.n_max):
        assert sched.add_robot() is not None
    assert len(sched.robots) == sched.n_max

    orders = []
    for tid in (21, 22):
        orders.extend(sched.place_order(tid, [menu[0]], spawn_customer_if_empty=False))

    for _ in range(1800):
        sched.step(SIM_DT, debug_robot_id="")
        if all(o.status == DishStatus.DELIVERED for o in orders) and all(
            r.state == RobotState.IDLE_IN_PARKING and not r.global_path for r in sched.robots
        ):
            break

    assert all(o.status == DishStatus.DELIVERED for o in orders)
    parked_count = 0
    for r in sched.robots:
        assert r.assigned_parking_slot is not None
        assert r.last_safety_brake is None or not r.last_safety_brake.emergency_stop
        if r.position.distance_to(r.assigned_parking_slot) <= 0.35:
            parked_count += 1
    assert parked_count >= sched.n_max - 1


def test_stuck_robot_replans_around_blocking_people() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(207))

    r = sched.add_robot()
    assert r is not None
    r.state = RobotState.MOVING_TO_TABLE_ORDER
    r.target_table_id = 3
    r.x, r.y = 6.5, 0.8
    r.stuck_replan_count = 1

    # Place 2 people blocking the 1.2m bottom corridor (y=0.2..1.4) at x=5.5.
    p1 = Person(id="P_BLK_1", x=5.5, y=0.6, state=PersonState.ENTERING)
    p2 = Person(id="P_BLK_2", x=5.5, y=1.1, state=PersonState.ENTERING)
    sched.roaming_people.extend([p1, p2])
    r.update_perception(sched.lidar, people=sched.all_people(), add_noise=False)

    res = sched._replan_for_current_state(r)
    assert res is not None and res.success
    # Replanned path should route around the corridor (y > 1.5), not through x=5.5, y=0.8.
    assert any(pt.y > 1.5 for pt in res.path)


def test_place_order_defers_dishes_until_customers_are_seated() -> None:
    sched = _make_scheduler(seed=208)
    r = sched.add_robot()
    assert r is not None
    tid = sched.rmap.tables[0].id

    created = sched.place_order(tid, [_fast_dish("pho", 1.0)], spawn_customer_if_empty=True)
    assert created == []
    assert sched.orders == []
    assert tid in sched.pending_table_orders
    assert sched.customer_flow.is_table_occupied(tid)
    assert r.state == RobotState.IDLE_IN_PARKING

    # Step until customers sit down and order is automatically created.
    _run_until(sched, lambda: len(sched.orders) == 1, max_seconds=60.0)
    assert tid not in sched.pending_table_orders
    assert sched.orders[0].table_id == tid
    assert sched.orders[0].status == DishStatus.PENDING_PICKUP


def test_robot_replan_uses_lidar_hits_not_oracle_people() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(209))
    r = sched.add_robot()
    assert r is not None
    r.x, r.y = 4.6, 4.0

    # Place a person behind the solid vertical wall (x=5.0..6.0) at x=6.6, y=4.0 (< 3.0m away
    # in Euclidean distance, outside wall inflation, and occluded from robot's LiDAR).
    hidden_person = Person(id="HIDDEN", x=6.6, y=4.0, state=PersonState.ENTERING)
    sched.roaming_people.append(hidden_person)
    r.update_perception(sched.lidar, people=sched.all_people(), add_noise=False)

    grid = sched._planning_grid_for(r, include_people=True)
    assert grid.is_world_point_free(6.6, 4.0)


def test_wide_table_t19_delivers_when_service_waypoint_blocked_by_people() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(210))

    r = sched.add_robot()
    assert r is not None
    t19 = next(t for t in rmap.tables if t.id == 19)
    order = sched.place_order(19, [_fast_dish("bun_bo", 0.1)], spawn_customer_if_empty=False)[0]
    order.status = DishStatus.IN_TRANSIT
    order.assigned_robot_id = r.id
    r.tray.append(order)
    r.state = RobotState.DELIVERING_FOOD
    r.target_table_id = 19
    r.x, r.y = 13.7, 4.3
    r.global_path = [Point2D(13.7, 4.3), t19.service_waypoint]

    # Place 3 exiting people blocking T19's service_waypoint (13.6, 4.7).
    for idx, py in enumerate((4.7, 4.85, 5.0)):
        sched.roaming_people.append(
            Person(id=f"BLK_T19_{idx}", x=13.6, y=py, state=PersonState.EXITING)
        )

    _run_until(sched, lambda: r.state == RobotState.SERVING_FOOD, max_seconds=5.0)
    assert r.state == RobotState.SERVING_FOOD
    _run_until(sched, lambda: order.status == DishStatus.DELIVERED, max_seconds=5.0)
    assert order.status == DishStatus.DELIVERED


def test_traffic_cost_map_spreads_robots_across_parallel_aisles() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")
    sched = TaskScheduler(rmap, menu, lidar_noise=False, rng=np.random.default_rng(211))

    r1 = sched.add_robot()
    r2 = sched.add_robot()
    assert r1 is not None and r2 is not None

    # R1 occupies the middle aisle (x=9.1) between T12-T14 and T15-T17.
    r1.state = RobotState.DELIVERING_FOOD
    r1.x, r1.y = 9.1, 5.0
    r1.global_path = [Point2D(9.1, y) for y in (8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)]

    # R2 starts at the top of the same hall going to the bottom aisle (9.1, 1.0).
    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.x, r2.y = 9.1, 8.5
    res = sched._plan_robot_to(r2, Point2D(9.1, 1.0))
    assert res.success
    # With traffic cost along x=9.1, R2 should divert to a parallel aisle (x < 7.0 or x > 11.0).
    assert any(pt.x < 7.0 or pt.x > 11.0 for pt in res.path)
