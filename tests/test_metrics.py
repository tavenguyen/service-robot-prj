"""Tests for realistic headless benchmark engine and KPI metrics collector."""

from __future__ import annotations

import json
from pathlib import Path

from core.map_io import load_map
from core.menu_io import load_menu
from core.metrics import (
    BenchmarkConfig,
    aggregate_by_config,
    export_results_csv,
    export_results_json,
    format_markdown_table,
    generate_customer_workload,
    run_benchmark,
)
from core.models import PlannerType, Point2D, RobotState
from core.task_scheduler import TaskScheduler


def test_deterministic_workload_reproducibility() -> None:
    rmap = load_map("config/maps/default_map.json")
    menu = load_menu("config/menu.json")

    w1 = generate_customer_workload(
        rmap, menu, seed=42, duration_s=60.0, interval_s=8.0, min_dishes=1, max_dishes=3
    )
    w2 = generate_customer_workload(
        rmap, menu, seed=42, duration_s=60.0, interval_s=8.0, min_dishes=1, max_dishes=3
    )
    assert len(w1) > 0
    assert w1 == w2


def test_run_benchmark_collects_realistic_kpis(tmp_path: Path) -> None:
    cfg = BenchmarkConfig(
        map_path="config/maps/default_map.json",
        scenario="normal",
        n_robots=4,
        roaming_people=2,
        duration_s=20.0,
        drain_s=85.0,
        order_interval_s=8.0,
        planner=PlannerType.ASTAR,
        enable_traffic_cost=True,
        lidar_noise=True,
        seed=7,
    )
    res = run_benchmark(cfg)

    assert res.n_robots == 4
    assert res.roaming_people == 2
    assert res.lidar_noise is True
    assert res.groups_spawned >= 1
    assert res.orders_delivered >= 1
    assert res.total_plans >= 1
    assert res.avg_plan_time_ms > 0.0
    assert res.avg_visited_nodes > 0.0
    assert res.avg_step_ms > 0.0
    assert res.collision_robot_robot == 0
    assert res.total_distance_m > 0.0

    # Verify aggregation, markdown formatting, CSV and JSON exports
    summary = aggregate_by_config([res])
    assert len(summary) == 1
    md = format_markdown_table(summary)
    assert "A*, TC=ON, CR=OFF, R=4, normal" in md

    csv_path = tmp_path / "out.csv"
    json_path = tmp_path / "out.json"
    export_results_csv([res], csv_path)
    export_results_json([res], json_path)
    assert csv_path.exists() and csv_path.read_text(encoding="utf-8").count("\n") >= 2
    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(parsed["runs"]) == 1
    assert parsed["runs"][0]["orders_delivered"] == res.orders_delivered


def test_ablation_traffic_cost_flag() -> None:
    rmap = load_map("config/maps/vie_restaurant.json")
    menu = load_menu("config/menu.json")

    sched_off = TaskScheduler(rmap, menu, lidar_noise=False, enable_traffic_cost=False)
    r1 = sched_off.add_robot()
    r2 = sched_off.add_robot()
    assert r1 is not None and r2 is not None

    r1.state = RobotState.DELIVERING_FOOD
    r1.x, r1.y = 9.1, 5.0
    r1.vx = 0.6
    r1.global_path = [Point2D(9.1, y) for y in (8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)]

    r2.state = RobotState.MOVING_TO_TABLE_ORDER
    r2.x, r2.y = 9.1, 8.5
    res_off = sched_off._plan_robot_to(r2, Point2D(9.1, 1.0))
    assert res_off.success
    # With traffic cost disabled, R2 takes the geometric shortest aisle (around x=9.1).
    assert all(7.5 <= pt.x <= 10.5 for pt in res_off.path)
