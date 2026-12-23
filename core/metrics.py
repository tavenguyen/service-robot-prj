"""Realistic headless benchmark engine and KPI tracker for restaurant_robot_sim."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

from core.map_io import load_map
from core.menu_io import load_menu
from core.models import (
    CUSTOMER_EATING_TIME_MAX,
    CUSTOMER_EATING_TIME_MIN,
    CUSTOMER_GROUP_MAX_SIZE,
    PARKING_SLOT_SPACING,
    SIM_DT,
    DishStatus,
    MenuItem,
    PersonState,
    PlannerType,
    RestaurantMap,
    RobotState,
)
from core.task_scheduler import TaskScheduler


class ScenarioPreset(str, Enum):
    """Built-in realistic restaurant workload presets."""

    NORMAL = "normal"
    RUSH_HOUR = "rush_hour"


@dataclass(frozen=True, slots=True)
class _PresetSpec:
    interval_s: float
    roaming_people: int
    min_dishes: int
    max_dishes: int
    duration_s: float
    drain_s: float


_PRESET_SPECS: dict[ScenarioPreset, _PresetSpec] = {
    ScenarioPreset.NORMAL: _PresetSpec(
        interval_s=10.0,
        roaming_people=3,
        min_dishes=1,
        max_dishes=3,
        duration_s=180.0,
        drain_s=90.0,
    ),
    ScenarioPreset.RUSH_HOUR: _PresetSpec(
        interval_s=4.0,
        roaming_people=8,
        min_dishes=2,
        max_dishes=4,
        duration_s=180.0,
        drain_s=90.0,
    ),
}


@dataclass(frozen=True, slots=True)
class CustomerArrivalEvent:
    """Single deterministic customer group arrival for fair A/B benchmarking."""

    arrival_time: float
    preferred_table_id: int
    group_size: int
    entrance_id: str
    eating_time: float
    menu_item_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Configuration for a single headless benchmark run."""

    map_path: str = "config/maps/vie_restaurant.json"
    menu_path: str = "config/menu.json"
    scenario: str = ScenarioPreset.NORMAL.value
    n_robots: int = 10
    roaming_people: int | None = None
    duration_s: float | None = None
    drain_s: float | None = None
    order_interval_s: float | None = None
    planner: PlannerType = PlannerType.ASTAR
    enable_traffic_cost: bool = True
    enable_cooperative_replan: bool = False
    lidar_noise: bool = True
    seed: int = 1


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Complete KPI summary and run metadata for a single benchmark execution."""

    # Metadata
    git_commit: str
    map_name: str
    scenario: str
    planner: str
    enable_traffic_cost: bool
    lidar_noise: bool
    parking_spacing_m: float
    n_robots: int
    roaming_people: int
    seed: int
    sim_duration_s: float
    wall_time_s: float

    # Customer experience KPIs
    groups_spawned: int
    tables_served: int
    avg_table_wait_s: float
    p95_table_wait_s: float
    avg_dish_delivery_s: float
    customer_stuck_replans: int
    stuck_customers_after_drain: int

    # Fleet & Navigation KPIs
    orders_created: int
    orders_delivered: int
    uncompleted_orders_after_drain: int
    throughput_orders_per_min: float
    total_distance_m: float
    distance_per_order_m: float
    stuck_events: int
    recovery_events: int
    max_robot_stall_s: float
    robot_active_pct: float
    robot_idle_pct: float
    robot_recovery_pct: float

    # Safety & Compute KPIs
    collision_robot_robot: int
    collision_robot_person: int
    emergency_stops: int
    min_robot_robot_dist_m: float
    min_robot_person_dist_m: float
    total_plans: int
    avg_plan_time_ms: float
    avg_visited_nodes: float
    avg_step_ms: float
    p95_step_ms: float
    enable_cooperative_replan: bool = False
    shortcut_evals: int = 0
    shortcut_switches: int = 0
    shortcut_rejected_hysteresis: int = 0
    shortcut_re_stuck_events: int = 0
    shortcut_total_saved_m: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _current_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _resolve_preset(name: str) -> _PresetSpec:
    try:
        return _PRESET_SPECS[ScenarioPreset(name.strip().lower())]
    except ValueError as exc:
        valid = ", ".join(p.value for p in ScenarioPreset)
        raise ValueError(f"Unknown scenario {name!r}; expected one of: {valid}") from exc


def generate_customer_workload(
    rmap: RestaurantMap,
    menu_items: Sequence[MenuItem],
    *,
    seed: int,
    duration_s: float,
    interval_s: float,
    min_dishes: int,
    max_dishes: int,
) -> list[CustomerArrivalEvent]:
    """Pre-generate a deterministic sequence of realistic customer waves from an isolated RNG."""
    if not rmap.tables or not rmap.entrances or not menu_items:
        return []

    eligible_tables = [t for t in rmap.tables if t.chairs]
    if not eligible_tables:
        return []

    # Isolate scenario RNG from simulation/LiDAR RNG so A/B comparisons share identical demand.
    rng = np.random.default_rng(int(seed) * 10007 + 17)
    events: list[CustomerArrivalEvent] = []
    t = 0.5
    while t < duration_s:
        table = eligible_tables[int(rng.integers(0, len(eligible_tables)))]
        max_k = min(len(table.chairs), CUSTOMER_GROUP_MAX_SIZE)
        group_size = int(rng.integers(1, max_k + 1))
        entrance = rmap.entrances[int(rng.integers(0, len(rmap.entrances)))]
        eating_time = float(rng.uniform(CUSTOMER_EATING_TIME_MIN, CUSTOMER_EATING_TIME_MAX))
        dish_count = int(rng.integers(min_dishes, max_dishes + 1))
        dish_indices = rng.integers(0, len(menu_items), size=dish_count)
        item_ids = tuple(menu_items[int(idx)].id for idx in dish_indices)

        events.append(
            CustomerArrivalEvent(
                arrival_time=t,
                preferred_table_id=table.id,
                group_size=group_size,
                entrance_id=entrance.id,
                eating_time=eating_time,
                menu_item_ids=item_ids,
            )
        )
        t += interval_s

    return events


class MetricsTracker:
    """Step-by-step KPI collector attached to a live TaskScheduler."""

    def __init__(self, scheduler: TaskScheduler) -> None:
        self.scheduler = scheduler
        self._order_created_at: dict[int, float] = {}
        self._order_delivered_at: dict[int, float] = {}
        self._active_table_batch_start: dict[int, float] = {}
        self._active_table_batch_orders: dict[int, set[int]] = defaultdict(set)
        self.table_wait_times: list[float] = []

        self._prev_group_ids: set[int] = set()
        self.tables_served: int = 0

        self._prev_plan_counts: dict[str, int] = {}
        self._prev_stuck_counts: dict[str, int] = {}
        self._prev_in_recovery: dict[str, bool] = {}
        self._cur_stall_s: dict[str, float] = defaultdict(float)
        self.max_robot_stall_s: float = 0.0

        self.plan_times_ms: list[float] = []
        self.visited_nodes_samples: list[int] = []
        self.step_times_ms: list[float] = []

        self.stuck_events: int = 0
        self.recovery_events: int = 0
        self.emergency_stops: int = 0
        self.collision_robot_robot: int = 0
        self.collision_robot_person: int = 0
        self.min_robot_robot_dist_m: float = math.inf
        self.min_robot_person_dist_m: float = math.inf

        self.active_robot_steps: int = 0
        self.idle_robot_steps: int = 0
        self.recovery_robot_steps: int = 0

    def record_step(self, dt: float, step_ms: float) -> None:
        """Sample all KPIs after a single TaskScheduler.step(dt) call."""
        self.step_times_ms.append(step_ms)
        sched = self.scheduler
        now = sched.sim_time

        # 1. Order & table-level wait tracking
        for order in sched.orders:
            oid = order.id
            if oid not in self._order_created_at:
                self._order_created_at[oid] = now
                tid = order.table_id
                if tid not in self._active_table_batch_start:
                    self._active_table_batch_start[tid] = now
                self._active_table_batch_orders[tid].add(oid)
            if order.status == DishStatus.DELIVERED and oid not in self._order_delivered_at:
                self._order_delivered_at[oid] = now

        for tid in list(self._active_table_batch_orders):
            oids = self._active_table_batch_orders[tid]
            if oids and all(oid in self._order_delivered_at for oid in oids):
                start_t = self._active_table_batch_start.pop(tid, now)
                end_t = max(self._order_delivered_at[oid] for oid in oids)
                self.table_wait_times.append(max(0.0, end_t - start_t))
                del self._active_table_batch_orders[tid]

        # 2. Completed customer groups (tables served & exited)
        cur_group_ids = set(sched.customer_flow.groups.keys())
        completed_groups = self._prev_group_ids - cur_group_ids
        self.tables_served += len(completed_groups)
        self._prev_group_ids = cur_group_ids

        # 3. Robot plans, stuck/recovery, utilization, safety
        robots = sched.robots
        moving_people = [p for p in sched.all_people() if p.is_dynamic_obstacle]

        for r in robots:
            rid = r.id
            prev_pc = self._prev_plan_counts.get(rid, 0)
            if r.plan_count > prev_pc:
                self.plan_times_ms.append(r.last_plan_time_ms)
                self.visited_nodes_samples.append(r.last_visited_nodes)
                self._prev_plan_counts[rid] = r.plan_count

            prev_sc = self._prev_stuck_counts.get(rid, 0)
            if r.stuck_replan_count > prev_sc:
                self.stuck_events += r.stuck_replan_count - prev_sc
            self._prev_stuck_counts[rid] = r.stuck_replan_count

            in_rec = r.recovery_timer > 0.0
            if in_rec and not self._prev_in_recovery.get(rid, False):
                self.recovery_events += 1
            self._prev_in_recovery[rid] = in_rec

            if in_rec:
                self.recovery_robot_steps += 1
            elif r.state == RobotState.IDLE_IN_PARKING and not r.global_path:
                self.idle_robot_steps += 1
            else:
                self.active_robot_steps += 1

            is_moving_task = bool(r.global_path) and r.state not in (
                RobotState.TAKING_ORDER,
                RobotState.SERVING_FOOD,
            )
            if is_moving_task and math.hypot(r.vx, r.vy) <= 0.03:
                self._cur_stall_s[rid] += dt
                if self._cur_stall_s[rid] > self.max_robot_stall_s:
                    self.max_robot_stall_s = self._cur_stall_s[rid]
            else:
                self._cur_stall_s[rid] = 0.0

            if r.last_safety_brake is not None and r.last_safety_brake.emergency_stop:
                self.emergency_stops += 1

        # 4. Pairwise physical collisions & minimum clearances
        n_r = len(robots)
        for i in range(n_r):
            ri = robots[i]
            for j in range(i + 1, n_r):
                rj = robots[j]
                d = math.hypot(ri.x - rj.x, ri.y - rj.y)
                if d < self.min_robot_robot_dist_m:
                    self.min_robot_robot_dist_m = d
                if d < (ri.radius + rj.radius) - 1e-3:
                    self.collision_robot_robot += 1

            for p in moving_people:
                d = math.hypot(ri.x - p.x, ri.y - p.y)
                if d < self.min_robot_person_dist_m:
                    self.min_robot_person_dist_m = d
                if d < (ri.radius + p.radius) - 1e-3:
                    self.collision_robot_person += 1


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def _mean(values: Sequence[float | int]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def run_benchmark(
    config: BenchmarkConfig,
    *,
    rmap: RestaurantMap | None = None,
    menu_items: Sequence[MenuItem] | None = None,
) -> BenchmarkResult:
    """Run a realistic 2-phase (load + drain) headless benchmark and return all KPIs."""
    preset = _resolve_preset(config.scenario)
    duration_s = preset.duration_s if config.duration_s is None else float(config.duration_s)
    drain_s = preset.drain_s if config.drain_s is None else float(config.drain_s)
    interval_s = (
        preset.interval_s if config.order_interval_s is None else float(config.order_interval_s)
    )
    roaming_count = (
        preset.roaming_people if config.roaming_people is None else int(config.roaming_people)
    )

    resolved_map = load_map(config.map_path) if rmap is None else rmap
    resolved_menu = list(load_menu(config.menu_path)) if menu_items is None else list(menu_items)
    menu_by_id = {item.id: item for item in resolved_menu}

    workload = generate_customer_workload(
        resolved_map,
        resolved_menu,
        seed=config.seed,
        duration_s=duration_s,
        interval_s=interval_s,
        min_dishes=preset.min_dishes,
        max_dishes=preset.max_dishes,
    )

    sched = TaskScheduler(
        resolved_map,
        resolved_menu,
        lidar_noise=config.lidar_noise,
        enable_traffic_cost=config.enable_traffic_cost,
        enable_cooperative_replan=config.enable_cooperative_replan,
        rng=np.random.default_rng(config.seed),
    )
    target_robots = min(int(config.n_robots), sched.n_max)
    for _ in range(target_robots):
        sched.add_robot(config.planner)
    if roaming_count > 0:
        sched.set_roaming_people_count(roaming_count)

    tracker = MetricsTracker(sched)
    event_idx = 0
    groups_spawned = 0
    wall_t0 = time.perf_counter()

    total_horizon_s = duration_s + drain_s
    max_steps = int(math.ceil(total_horizon_s / SIM_DT))

    for _ in range(max_steps):
        # Phase 1: inject deterministic customer waves while sim_time < duration_s
        while event_idx < len(workload) and sched.sim_time >= workload[event_idx].arrival_time:
            ev = workload[event_idx]
            event_idx += 1
            avail = sched.customer_flow.available_table_ids()
            if not avail:
                continue
            tid = ev.preferred_table_id if ev.preferred_table_id in avail else avail[0]
            grp = sched.customer_flow.spawn_group_for_table(
                tid,
                auto_order_on_seated=True,
                group_size=ev.group_size,
                entrance_id=ev.entrance_id,
                eating_time=ev.eating_time,
            )
            if grp is not None:
                groups_spawned += 1
                items = [menu_by_id[mid] for mid in ev.menu_item_ids if mid in menu_by_id]
                if items:
                    sched.pending_table_orders[tid] = items

        step_t0 = time.perf_counter()
        sched.step(SIM_DT, debug_robot_id="")
        step_ms = (time.perf_counter() - step_t0) * 1000.0
        tracker.record_step(SIM_DT, step_ms)

        # Early exit during Phase 2 (drain) once all orders delivered and all customers exited.
        if (
            sched.sim_time >= duration_s
            and event_idx >= len(workload)
            and not sched.active_orders()
            and not sched.pending_table_orders
            and not sched.customer_flow.groups
        ):
            break

    wall_time_s = time.perf_counter() - wall_t0

    orders_created = len(sched.orders)
    orders_delivered = sum(1 for o in sched.orders if o.status == DishStatus.DELIVERED)
    uncompleted = orders_created - orders_delivered
    dish_deliv_times = [
        tracker._order_delivered_at[oid] - tracker._order_created_at[oid]
        for oid in tracker._order_delivered_at
        if oid in tracker._order_created_at
    ]

    total_dist = sum(r.total_distance for r in sched.robots)
    total_robot_steps = (
        tracker.active_robot_steps + tracker.idle_robot_steps + tracker.recovery_robot_steps
    )
    active_pct = (
        100.0 * tracker.active_robot_steps / total_robot_steps if total_robot_steps > 0 else 0.0
    )
    idle_pct = (
        100.0 * tracker.idle_robot_steps / total_robot_steps if total_robot_steps > 0 else 0.0
    )
    rec_pct = (
        100.0 * tracker.recovery_robot_steps / total_robot_steps if total_robot_steps > 0 else 0.0
    )

    stuck_customers = sum(
        1
        for p in sched.customer_flow.active_people()
        if p.state in (PersonState.ENTERING, PersonState.EXITING)
    )

    sim_minutes = max(sched.sim_time / 60.0, 1e-6)
    min_rr = (
        tracker.min_robot_robot_dist_m
        if math.isfinite(tracker.min_robot_robot_dist_m)
        else -1.0
    )
    min_rp = (
        tracker.min_robot_person_dist_m
        if math.isfinite(tracker.min_robot_person_dist_m)
        else -1.0
    )

    return BenchmarkResult(
        git_commit=_current_git_commit(),
        map_name=Path(config.map_path).name,
        scenario=config.scenario,
        planner=config.planner.value,
        enable_traffic_cost=config.enable_traffic_cost,
        enable_cooperative_replan=config.enable_cooperative_replan,
        lidar_noise=config.lidar_noise,
        parking_spacing_m=PARKING_SLOT_SPACING,
        n_robots=len(sched.robots),
        roaming_people=roaming_count,
        seed=config.seed,
        sim_duration_s=round(sched.sim_time, 2),
        wall_time_s=round(wall_time_s, 2),
        groups_spawned=groups_spawned,
        tables_served=tracker.tables_served,
        avg_table_wait_s=round(_mean(tracker.table_wait_times), 2),
        p95_table_wait_s=round(_percentile(tracker.table_wait_times, 95.0), 2),
        avg_dish_delivery_s=round(_mean(dish_deliv_times), 2),
        customer_stuck_replans=sched.customer_flow.replan_count,
        stuck_customers_after_drain=stuck_customers,
        orders_created=orders_created,
        orders_delivered=orders_delivered,
        uncompleted_orders_after_drain=uncompleted,
        throughput_orders_per_min=round(orders_delivered / sim_minutes, 2),
        total_distance_m=round(total_dist, 2),
        distance_per_order_m=round(total_dist / orders_delivered, 2) if orders_delivered > 0 else 0.0,
        stuck_events=tracker.stuck_events,
        recovery_events=tracker.recovery_events,
        max_robot_stall_s=round(tracker.max_robot_stall_s, 2),
        robot_active_pct=round(active_pct, 1),
        robot_idle_pct=round(idle_pct, 1),
        robot_recovery_pct=round(rec_pct, 1),
        collision_robot_robot=tracker.collision_robot_robot,
        collision_robot_person=tracker.collision_robot_person,
        emergency_stops=tracker.emergency_stops,
        min_robot_robot_dist_m=round(min_rr, 3) if min_rr >= 0.0 else -1.0,
        min_robot_person_dist_m=round(min_rp, 3) if min_rp >= 0.0 else -1.0,
        total_plans=len(tracker.plan_times_ms),
        avg_plan_time_ms=round(_mean(tracker.plan_times_ms), 2),
        avg_visited_nodes=round(_mean(tracker.visited_nodes_samples), 1),
        avg_step_ms=round(_mean(tracker.step_times_ms), 2),
        p95_step_ms=round(_percentile(tracker.step_times_ms, 95.0), 2),
        shortcut_evals=sched.shortcut_evals,
        shortcut_switches=sched.shortcut_switches,
        shortcut_rejected_hysteresis=sched.shortcut_rejected_hysteresis,
        shortcut_re_stuck_events=sched.shortcut_re_stuck_events,
        shortcut_total_saved_m=round(sched.shortcut_total_saved_m, 2),
    )


def aggregate_by_config(results: Sequence[BenchmarkResult]) -> list[dict[str, Any]]:
    """Average KPIs across seeds for each (planner, TC, CR, n_robots, scenario)."""
    grouped: dict[tuple[str, bool, bool, int, str], list[BenchmarkResult]] = defaultdict(list)
    for res in results:
        key = (
            res.planner,
            res.enable_traffic_cost,
            res.enable_cooperative_replan,
            res.n_robots,
            res.scenario,
        )
        grouped[key].append(res)

    summary_rows: list[dict[str, Any]] = []
    for (planner, tc, cr, n_robots, scenario), items in grouped.items():
        summary_rows.append(
            {
                "config": (
                    f"{planner}, TC={'ON' if tc else 'OFF'}, "
                    f"CR={'ON' if cr else 'OFF'}, R={n_robots}, {scenario}"
                ),
                "seeds": len(items),
                "delivered": round(_mean([r.orders_delivered for r in items]), 1),
                "uncompleted": round(_mean([r.uncompleted_orders_after_drain for r in items]), 1),
                "tables_served": round(_mean([r.tables_served for r in items]), 1),
                "avg_wait_s": round(_mean([r.avg_table_wait_s for r in items]), 2),
                "p95_wait_s": round(_mean([r.p95_table_wait_s for r in items]), 2),
                "dist_per_order": round(_mean([r.distance_per_order_m for r in items]), 2),
                "stuck": round(_mean([r.stuck_events for r in items]), 1),
                "recovery": round(_mean([r.recovery_events for r in items]), 1),
                "cust_replan": round(_mean([r.customer_stuck_replans for r in items]), 1),
                "coll_rr": round(_mean([r.collision_robot_robot for r in items]), 1),
                "coll_rp": round(_mean([r.collision_robot_person for r in items]), 1),
                "plan_ms": round(_mean([r.avg_plan_time_ms for r in items]), 2),
                "nodes": round(_mean([r.avg_visited_nodes for r in items]), 0),
                "step_ms": round(_mean([r.avg_step_ms for r in items]), 2),
                "sw": round(_mean([r.shortcut_switches for r in items]), 1),
                "saved_m": round(_mean([r.shortcut_total_saved_m for r in items]), 2),
                "re_stk": round(_mean([r.shortcut_re_stuck_events for r in items]), 1),
            }
        )
    return summary_rows


def format_markdown_table(summary_rows: Sequence[dict[str, Any]]) -> str:
    """Format aggregated benchmark rows as a readable Markdown table."""
    if not summary_rows:
        return "(no results)"
    headers = list(summary_rows[0].keys())
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in summary_rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines)


def export_results_csv(results: Sequence[BenchmarkResult], path: Path | str) -> None:
    """Write raw per-seed BenchmarkResult rows to a CSV file."""
    if not results:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.to_dict() for r in results]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_results_json(results: Sequence[BenchmarkResult], path: Path | str) -> None:
    """Write raw per-seed BenchmarkResult rows and aggregated summary to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": aggregate_by_config(results),
        "runs": [r.to_dict() for r in results],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
