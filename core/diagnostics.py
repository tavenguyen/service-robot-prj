"""Map-agnostic algorithmic diagnostics and anti-leakage Dev/Held-Out evaluation."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from core.fleet_optimizer import (
    DEFAULT_FLEET_PROFILES_PATH,
    CandidateFleetMetrics,
    FleetProfile,
)
from core.map_io import load_map
from core.menu_io import load_menu
from core.metrics import (
    BenchmarkConfig,
    _resolve_preset,
    generate_customer_workload,
)
from core.models import (
    SIM_DT,
    DishStatus,
    PlannerType,
    RestaurantMap,
    RobotState,
)
from core.task_scheduler import TaskScheduler

REALTIME_STEP_BUDGET_MS: float = 50.0
ROOT_CAUSES: tuple[str, ...] = (
    "BLOCKED_BY_ROBOT",
    "BLOCKED_BY_PERSON",
    "WAITING_PICKUP_QUEUE",
    "PARKING_CONGESTION",
    "STATIC_OR_NAV_TRAP",
)

HOLDOUT_SUITE: tuple[tuple[str, str, int, tuple[int, ...]], ...] = (
    ("config/maps/default_map.json", "rush_hour", 8, (101, 102, 103)),
    ("config/maps/vie_restaurant.json", "rush_hour", 8, (101, 102, 103)),
)


@dataclass(frozen=True, slots=True)
class CongestionDip:
    """Non-linear regression detected when adding robots degrades performance."""

    prev_r: int
    curr_r: int
    completion_drop_pct: float
    stuck_delta: float
    dist_increase_pct: float
    reason: str


@dataclass(frozen=True, slots=True)
class ProfileDiagnostic:
    """Macro diagnostic summary derived solely from a cached FleetProfile."""

    map_name: str
    scenario: str
    map_hash: str
    recommended_robots: int
    n_max: int
    pareto_robots: tuple[int, ...]
    congestion_dips: tuple[CongestionDip, ...]
    high_cpu_robots: tuple[int, ...]
    insights: tuple[str, ...]


def analyze_fleet_profile(profile: FleetProfile) -> ProfileDiagnostic:
    """Analyze a FleetProfile for Pareto frontier, congestion dips, and compute headroom."""
    ordered = sorted(profile.candidates, key=lambda c: c.n_robots)
    pareto: list[int] = []
    for c in ordered:
        dominated = any(
            o is not c
            and o.completion_rate >= c.completion_rate
            and o.avg_wait_s <= c.avg_wait_s
            and o.n_robots <= c.n_robots
            and (
                o.completion_rate > c.completion_rate
                or o.avg_wait_s < c.avg_wait_s
                or o.n_robots < c.n_robots
            )
            for o in ordered
        )
        if not dominated:
            pareto.append(c.n_robots)

    dips: list[CongestionDip] = []
    best_so_far: CandidateFleetMetrics | None = None
    for c in ordered:
        if best_so_far is not None:
            comp_drop = (best_so_far.completion_rate - c.completion_rate) * 100.0
            stuck_delta = c.avg_stuck - best_so_far.avg_stuck
            dist_inc = (
                (c.avg_dist_per_order - best_so_far.avg_dist_per_order)
                / best_so_far.avg_dist_per_order
                * 100.0
                if best_so_far.avg_dist_per_order > 1e-6
                else 0.0
            )
            reasons: list[str] = []
            if comp_drop >= 5.0:
                reasons.append(f"completion -{comp_drop:.1f}%")
            if stuck_delta >= 2.5 and c.avg_stuck >= max(2.0, 1.8 * max(0.5, best_so_far.avg_stuck)):
                reasons.append(f"stuck +{stuck_delta:.1f}")
            if dist_inc >= 25.0:
                reasons.append(f"dist/order +{dist_inc:.0f}%")
            if reasons:
                dips.append(
                    CongestionDip(
                        prev_r=best_so_far.n_robots,
                        curr_r=c.n_robots,
                        completion_drop_pct=round(comp_drop, 1),
                        stuck_delta=round(stuck_delta, 2),
                        dist_increase_pct=round(dist_inc, 1),
                        reason=", ".join(reasons),
                    )
                )
        if best_so_far is None or c.completion_rate >= best_so_far.completion_rate:
            best_so_far = c

    high_cpu = [c.n_robots for c in ordered if c.avg_step_ms >= 0.40 * REALTIME_STEP_BUDGET_MS]

    insights: list[str] = []
    if dips:
        worst = max(dips, key=lambda d: d.completion_drop_pct)
        insights.append(
            f"Phát hiện congestion dip mạnh tại R={worst.curr_r} so với R={worst.prev_r} "
            f"({worst.reason}) — dấu hiệu tranh chấp lối hẹp/cổ chai hoặc routing đi vòng."
        )
    if high_cpu:
        insights.append(
            f"Chi phí mô phỏng vượt 40% ngân sách 50ms/step tại R={high_cpu} "
            f"(cân nhắc tối ưu tần suất replan/DWA khi chạy đội lớn)."
        )
    if not dips and ordered:
        last = ordered[-1]
        if last.completion_rate >= 0.99:
            insights.append(
                f"Đường cong mượt, đạt bão hòa hoàn thành tại R*={profile.recommended_robots} "
                f"(không cần thêm robot vượt {profile.recommended_robots})."
            )
        else:
            insights.append(
                f"Chưa đạt 100% ở mọi R (tốt nhất {max(c.completion_rate for c in ordered) * 100:.1f}%) "
                f"— kiểm tra pha drain hoặc năng lực bếp/cổ chai."
            )

    return ProfileDiagnostic(
        map_name=profile.map_name,
        scenario=profile.scenario,
        map_hash=profile.map_hash,
        recommended_robots=profile.recommended_robots,
        n_max=profile.n_max,
        pareto_robots=tuple(pareto),
        congestion_dips=tuple(dips),
        high_cpu_robots=tuple(high_cpu),
        insights=tuple(insights),
    )


def format_profile_diagnostics_markdown(profiles_path: Path | str) -> str:
    """Load fleet_profiles.json and format macro diagnostic insights as Markdown."""
    path = Path(profiles_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_profiles = data.get("profiles", {})
    lines = ["## Phân tích Profile Đội Robot (Macro Diagnostics)", ""]
    if not raw_profiles:
        lines.append("_Chưa có dữ liệu profile trong file cache._")
        return "\n".join(lines)

    for raw in raw_profiles.values():
        profile = FleetProfile.from_dict(raw)
        diag = analyze_fleet_profile(profile)
        lines.append(
            f"### {diag.map_name} — `{diag.scenario}` "
            f"(hash=`{diag.map_hash}`, R*=`{diag.recommended_robots}` / {diag.n_max})"
        )
        lines.append(f"- **Pareto front (R):** `{list(diag.pareto_robots)}`")
        if diag.congestion_dips:
            dip_desc = "; ".join(
                f"R={d.prev_r}→{d.curr_r} ({d.reason})" for d in diag.congestion_dips
            )
            lines.append(f"- **Congestion dips:** {dip_desc}")
        if diag.high_cpu_robots:
            lines.append(f"- **CPU > 40% ngân sách 50ms:** R=`{list(diag.high_cpu_robots)}`")
        for note in diag.insights:
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class HotspotCell:
    """Single 1m x 1m grid cell with elevated stuck/stall counts."""

    cell_x: int
    cell_y: int
    stuck_count: int
    stall_s: float
    nearest_landmark: str


@dataclass(frozen=True, slots=True)
class WaitBreakdown:
    """Average seconds spent in each stage of an order's lifecycle."""

    order_take_s: float
    pickup_return_s: float
    cook_s: float
    delivery_s: float


@dataclass(frozen=True, slots=True)
class SpatialDiagnosis:
    """Full root-cause, wait-time breakdown, and spatial heatmap from one diagnostic run."""

    map_name: str
    scenario: str
    n_robots: int
    seed: int
    orders_created: int
    orders_delivered: int
    uncompleted_orders: int
    stuck_events: int
    collisions: int
    root_causes: dict[str, int]
    wait_breakdown: WaitBreakdown
    top_hotspots: tuple[HotspotCell, ...]
    heatmap_counts: list[list[int]]
    cell_size_m: float
    distance_per_order_m: float = 0.0
    avg_step_ms: float = 0.0
    cooperative_replan: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _nearest_landmark(rmap: RestaurantMap, x: float, y: float) -> str:
    best_dist = math.inf
    best_label = "hall"
    pz = rmap.kitchen.parking_zone
    if pz is not None:
        x0, y0, x1, y1 = pz.bounds
        cx = min(max(x, x0), x1)
        cy = min(max(y, y0), y1)
        d = math.hypot(x - cx, y - cy)
        if d < best_dist:
            best_dist = d
            best_label = "PARKING"
    for wp in rmap.kitchen.pickup_waypoints:
        d = math.hypot(x - wp.x, y - wp.y)
        if d < best_dist:
            best_dist = d
            best_label = wp.id
    for tbl in rmap.tables:
        d = math.hypot(x - tbl.x, y - tbl.y)
        if d < best_dist:
            best_dist = d
            best_label = f"T{tbl.id}"
    for ent in rmap.entrances:
        ec = ent.center
        d = math.hypot(x - ec.x, y - ec.y)
        if d < best_dist:
            best_dist = d
            best_label = ent.id
    return best_label


def _classify_stuck_cause(sched: TaskScheduler, robot: Any) -> str:
    rmap = sched.rmap
    # 1. Near pickup queue
    for wp in rmap.kitchen.pickup_waypoints:
        if math.hypot(robot.x - wp.x, robot.y - wp.y) <= 1.0:
            return "WAITING_PICKUP_QUEUE"

    # 2. Inside/near parking zone
    if sched._is_in_or_near_parking_zone(robot, margin=0.4):
        return "PARKING_CONGESTION"

    # 3. Another robot nearby
    for other in sched.robots:
        if other is robot:
            continue
        if math.hypot(other.x - robot.x, other.y - robot.y) <= 0.9:
            return "BLOCKED_BY_ROBOT"

    # 4. Person/non-robot LiDAR hit nearby
    scan = robot.last_scan
    if scan is not None and scan.hit_points.size > 0:
        for hx, hy in scan.hit_points:
            fx = float(hx)
            fy = float(hy)
            if (
                math.hypot(fx - robot.x, fy - robot.y) <= 0.8
                and sched.global_grid.is_world_point_free(fx, fy)
            ):
                return "BLOCKED_BY_PERSON"

    return "STATIC_OR_NAV_TRAP"


def run_spatial_diagnosis(
    config: BenchmarkConfig,
    *,
    cell_size_m: float = 1.0,
) -> SpatialDiagnosis:
    """Run one headless simulation capturing stuck root causes, heatmap, and wait breakdown."""
    preset = _resolve_preset(config.scenario)
    duration_s = preset.duration_s if config.duration_s is None else float(config.duration_s)
    drain_s = preset.drain_s if config.drain_s is None else float(config.drain_s)
    interval_s = (
        preset.interval_s if config.order_interval_s is None else float(config.order_interval_s)
    )
    roaming_count = (
        preset.roaming_people if config.roaming_people is None else int(config.roaming_people)
    )

    rmap = load_map(config.map_path)
    menu_items = load_menu(config.menu_path)
    menu_by_id = {item.id: item for item in menu_items}

    workload = generate_customer_workload(
        rmap,
        menu_items,
        seed=config.seed,
        duration_s=duration_s,
        interval_s=interval_s,
        min_dishes=preset.min_dishes,
        max_dishes=preset.max_dishes,
    )

    import time

    sched = TaskScheduler(
        rmap,
        menu_items,
        lidar_noise=config.lidar_noise,
        enable_traffic_cost=config.enable_traffic_cost,
        enable_cooperative_replan=config.enable_cooperative_replan,
        rng=np.random.default_rng(config.seed),
    )
    step_times_ms: list[float] = []
    for _ in range(min(int(config.n_robots), sched.n_max)):
        sched.add_robot(config.planner)
    if roaming_count > 0:
        sched.set_roaming_people_count(roaming_count)

    cols = max(1, int(math.ceil(rmap.width / cell_size_m)))
    rows = max(1, int(math.ceil(rmap.height / cell_size_m)))
    heatmap = np.zeros((rows, cols), dtype=np.int32)
    stall_map = np.zeros((rows, cols), dtype=np.float64)
    root_counts: Counter[str] = Counter({k: 0 for k in ROOT_CAUSES})

    prev_stuck: dict[str, int] = {}
    stuck_events = 0
    collisions = 0

    # Per-order stage timestamps
    t_created: dict[int, float] = {}
    t_collected: dict[int, float] = {}
    t_cooking: dict[int, float] = {}
    t_ready: dict[int, float] = {}
    t_delivered: dict[int, float] = {}
    prev_status: dict[int, DishStatus] = {}

    event_idx = 0
    max_steps = int(math.ceil((duration_s + drain_s) / SIM_DT))
    for _ in range(max_steps):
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
                items = [menu_by_id[mid] for mid in ev.menu_item_ids if mid in menu_by_id]
                if items:
                    sched.pending_table_orders[tid] = items

        step_t0 = time.perf_counter()
        sched.step(SIM_DT, debug_robot_id="")
        step_times_ms.append((time.perf_counter() - step_t0) * 1000.0)

        # Track order stage transitions
        now = sched.sim_time
        for order in sched.orders:
            oid = order.id
            st = order.status
            if oid not in t_created:
                t_created[oid] = now
            if prev_status.get(oid) != st:
                if st == DishStatus.ORDER_COLLECTED and oid not in t_collected:
                    t_collected[oid] = now
                elif st == DishStatus.COOKING and oid not in t_cooking:
                    t_cooking[oid] = now
                elif st == DishStatus.READY_FOR_DELIVERY and oid not in t_ready:
                    t_ready[oid] = now
                elif st == DishStatus.DELIVERED and oid not in t_delivered:
                    t_delivered[oid] = now
                prev_status[oid] = st

        # Track stuck events & stall time
        for r in sched.robots:
            cx = min(cols - 1, max(0, int(r.x / cell_size_m)))
            cy = min(rows - 1, max(0, int(r.y / cell_size_m)))
            is_moving_state = r.state in (
                RobotState.MOVING_TO_TABLE_ORDER,
                RobotState.RETURNING_TO_PICKUP,
                RobotState.AT_PICKUP_COUNTER,
                RobotState.DELIVERING_FOOD,
            )
            if is_moving_state and math.hypot(r.vx, r.vy) <= 0.05:
                stall_map[cy, cx] += SIM_DT

            prev_sc = prev_stuck.get(r.id, 0)
            if r.stuck_replan_count > prev_sc:
                stuck_events += r.stuck_replan_count - prev_sc
                cause = _classify_stuck_cause(sched, r)
                root_counts[cause] += 1
                heatmap[cy, cx] += 1
            prev_stuck[r.id] = r.stuck_replan_count

        # Track robot-robot collisions
        for i, ra in enumerate(sched.robots):
            for rb in sched.robots[i + 1 :]:
                if math.hypot(ra.x - rb.x, ra.y - rb.y) < (ra.radius + rb.radius - 0.01):
                    collisions += 1

        if (
            sched.sim_time >= duration_s
            and event_idx >= len(workload)
            and not sched.active_orders()
            and not sched.pending_table_orders
            and not sched.customer_flow.groups
        ):
            break

    def _avg_stage(t_start: dict[int, float], t_end: dict[int, float]) -> float:
        vals = [t_end[oid] - t_start[oid] for oid in t_end if oid in t_start]
        return round(sum(vals) / len(vals), 2) if vals else 0.0

    breakdown = WaitBreakdown(
        order_take_s=_avg_stage(t_created, t_collected),
        pickup_return_s=_avg_stage(t_collected, t_cooking),
        cook_s=_avg_stage(t_cooking, t_ready),
        delivery_s=_avg_stage(t_ready, t_delivered),
    )

    hotspots: list[HotspotCell] = []
    for cy in range(rows):
        for cx in range(cols):
            sc = int(heatmap[cy, cx])
            sm = float(stall_map[cy, cx])
            if sc > 0 or sm >= 5.0:
                wx = (cx + 0.5) * cell_size_m
                wy = (cy + 0.5) * cell_size_m
                hotspots.append(
                    HotspotCell(
                        cell_x=cx,
                        cell_y=cy,
                        stuck_count=sc,
                        stall_s=round(sm, 1),
                        nearest_landmark=_nearest_landmark(rmap, wx, wy),
                    )
                )
    hotspots.sort(key=lambda h: (h.stuck_count, h.stall_s), reverse=True)

    orders_created = len(sched.orders)
    orders_delivered = sum(1 for o in sched.orders if o.status == DishStatus.DELIVERED)
    total_dist = sum(r.total_distance for r in sched.robots)
    dist_per_order = round(total_dist / orders_delivered, 2) if orders_delivered > 0 else 0.0
    avg_step = round(sum(step_times_ms) / len(step_times_ms), 2) if step_times_ms else 0.0
    coop_stats = {
        "enabled": config.enable_cooperative_replan,
        "evals": sched.shortcut_evals,
        "switches": sched.shortcut_switches,
        "rejected": sched.shortcut_rejected_hysteresis,
        "re_stuck": sched.shortcut_re_stuck_events,
        "saved_m": round(sched.shortcut_total_saved_m, 2),
    }
    return SpatialDiagnosis(
        map_name=Path(config.map_path).name,
        scenario=config.scenario,
        n_robots=len(sched.robots),
        seed=config.seed,
        orders_created=orders_created,
        orders_delivered=orders_delivered,
        uncompleted_orders=orders_created - orders_delivered,
        stuck_events=stuck_events,
        collisions=collisions,
        root_causes={k: int(root_counts[k]) for k in ROOT_CAUSES},
        wait_breakdown=breakdown,
        top_hotspots=tuple(hotspots[:8]),
        heatmap_counts=heatmap.tolist(),
        cell_size_m=cell_size_m,
        distance_per_order_m=dist_per_order,
        avg_step_ms=avg_step,
        cooperative_replan=coop_stats,
    )


def aggregate_spatial_diagnoses(items: Sequence[SpatialDiagnosis]) -> dict[str, Any]:
    """Aggregate multiple seeds of SpatialDiagnosis into a single summary dict."""
    if not items:
        raise ValueError("items must not be empty")
    n = len(items)
    total_roots: Counter[str] = Counter({k: 0 for k in ROOT_CAUSES})
    heat_sum = np.zeros_like(np.asarray(items[0].heatmap_counts, dtype=np.int32))
    hotspot_agg: dict[tuple[int, int], tuple[int, float, str]] = {}

    for d in items:
        for k, v in d.root_causes.items():
            total_roots[k] += v
        heat_sum += np.asarray(d.heatmap_counts, dtype=np.int32)
        for h in d.top_hotspots:
            key = (h.cell_x, h.cell_y)
            prev_sc, prev_sm, _ = hotspot_agg.get(key, (0, 0.0, h.nearest_landmark))
            hotspot_agg[key] = (prev_sc + h.stuck_count, prev_sm + h.stall_s, h.nearest_landmark)

    total_stuck = sum(total_roots.values())
    root_pct = {
        k: round(100.0 * total_roots[k] / total_stuck, 1) if total_stuck > 0 else 0.0
        for k in ROOT_CAUSES
    }

    avg_breakdown = {
        "order_take_s": round(sum(d.wait_breakdown.order_take_s for d in items) / n, 2),
        "pickup_return_s": round(sum(d.wait_breakdown.pickup_return_s for d in items) / n, 2),
        "cook_s": round(sum(d.wait_breakdown.cook_s for d in items) / n, 2),
        "delivery_s": round(sum(d.wait_breakdown.delivery_s for d in items) / n, 2),
    }

    top_hotspots = sorted(
        [
            {
                "x": cx,
                "y": cy,
                "stuck_total": sc,
                "stall_s_avg": round(sm / n, 1),
                "landmark": lm,
            }
            for (cx, cy), (sc, sm, lm) in hotspot_agg.items()
        ],
        key=lambda item: (item["stuck_total"], item["stall_s_avg"]),
        reverse=True,
    )[:5]

    avg_created = sum(d.orders_created for d in items) / n
    avg_delivered = sum(d.orders_delivered for d in items) / n
    coop_items = [d.cooperative_replan for d in items if d.cooperative_replan is not None]
    coop_summary: dict[str, Any] | None = None
    if coop_items:
        total_sw = sum(int(c["switches"]) for c in coop_items)
        total_re = sum(int(c["re_stuck"]) for c in coop_items)
        coop_summary = {
            "enabled": bool(coop_items[0]["enabled"]),
            "evals_total": sum(int(c["evals"]) for c in coop_items),
            "switches_total": total_sw,
            "rejected_total": sum(int(c["rejected"]) for c in coop_items),
            "re_stuck_total": total_re,
            "re_stuck_rate": round(total_re / total_sw, 3) if total_sw > 0 else 0.0,
            "saved_m_total": round(sum(float(c["saved_m"]) for c in coop_items), 2),
        }
    return {
        "map_name": items[0].map_name,
        "scenario": items[0].scenario,
        "n_robots": items[0].n_robots,
        "seeds": [d.seed for d in items],
        "completion_rate": round(avg_delivered / avg_created, 4) if avg_created > 0 else 0.0,
        "avg_delivered": round(avg_delivered, 2),
        "avg_orders_created": round(avg_created, 2),
        "avg_uncompleted": round(sum(d.uncompleted_orders for d in items) / n, 2),
        "avg_stuck": round(sum(d.stuck_events for d in items) / n, 2),
        "avg_dist_per_order": round(sum(d.distance_per_order_m for d in items) / n, 2),
        "avg_step_ms": round(sum(d.avg_step_ms for d in items) / n, 2),
        "total_collisions": sum(d.collisions for d in items),
        "root_causes_total": dict(total_roots),
        "root_causes_pct": root_pct,
        "wait_breakdown_s": avg_breakdown,
        "top_hotspots": top_hotspots,
        "heatmap_counts": heat_sum.tolist(),
        "cooperative_replan": coop_summary,
    }


def _render_ascii_heatmap(heatmap_counts: Sequence[Sequence[int]]) -> str:
    arr = np.asarray(heatmap_counts, dtype=np.int32)
    if arr.size == 0:
        return ""
    palette = " .:-=+*#%@"
    vmax = int(arr.max())
    lines: list[str] = []
    # Top row = highest world Y
    for row in reversed(arr):
        chars: list[str] = []
        for val in row:
            if val <= 0 or vmax <= 0:
                chars.append(".")
            else:
                idx = min(len(palette) - 1, max(1, int(round(val / vmax * (len(palette) - 1)))))
                chars.append(palette[idx])
        lines.append("".join(chars))
    return "\n".join(lines)


def format_diagnosis_markdown(summary: dict[str, Any]) -> str:
    """Format an aggregated spatial diagnosis summary as Markdown."""
    wb = summary["wait_breakdown_s"]
    lines = [
        f"## Chẩn đoán Nguyên nhân Gốc: `{summary['map_name']}` "
        f"({summary['scenario']}, R={summary['n_robots']}, seeds={summary['seeds']})",
        "",
        f"- **Hoàn thành:** {summary['completion_rate'] * 100:.1f}% "
        f"({summary['avg_delivered']}/{summary['avg_orders_created']}, "
        f"chưa xong {summary['avg_uncompleted']})",
        f"- **Stuck TB / seed:** {summary['avg_stuck']} | **Va chạm:** {summary['total_collisions']}",
        "",
        "### 1. Phân loại nguyên nhân `stuck` (tổng hợp các seed)",
        "| Nguyên nhân | Số lần | Tỷ trọng |",
        "| :--- | :---: | :---: |",
    ]
    for cause in ROOT_CAUSES:
        lines.append(
            f"| `{cause}` | {summary['root_causes_total'].get(cause, 0)} | "
            f"{summary['root_causes_pct'].get(cause, 0.0):.1f}% |"
        )

    lines.extend(
        [
            "",
            "### 2. Phân rã thời gian chờ trung bình 4 khâu",
            "| Khâu | Thời gian TB (s) |",
            "| :--- | :---: |",
            f"| Khách đặt → Robot tới nhận order | {wb['order_take_s']:.2f} |",
            f"| Nhận order → Robot về bếp | {wb['pickup_return_s']:.2f} |",
            f"| Bếp nấu món | {wb['cook_s']:.2f} |",
            f"| Món chín → Giao tới bàn | {wb['delivery_s']:.2f} |",
            "",
            "### 3. Top 5 điểm nóng `stuck` (ô `1m × 1m`)",
            "| Ô (x, y) | Tổng `stuck` | Đứng yên TB (s) | Gần nhất |",
            "| :---: | :---: | :---: | :---: |",
        ]
    )
    for h in summary["top_hotspots"]:
        lines.append(
            f"| ({h['x']}, {h['y']}) | {h['stuck_total']} | {h['stall_s_avg']:.1f} | {h['landmark']} |"
        )

    lines.extend(
        [
            "",
            "### 4. Heatmap `stuck` (trục Y từ trên xuống, `.` = 0, `#/@` = điểm nóng)",
            "```text",
            _render_ascii_heatmap(summary["heatmap_counts"]),
            "```",
        ]
    )
    coop = summary.get("cooperative_replan")
    if isinstance(coop, dict) and coop.get("enabled"):
        lines.extend(
            [
                "",
                "### 5. Chỉ số Cooperative Replan",
                f"- **Evals:** `{coop['evals_total']}` | **Switches:** `{coop['switches_total']}` "
                f"| **Rejected (hysteresis):** `{coop['rejected_total']}` "
                f"| **Re-stuck:** `{coop['re_stuck_total']}` (`{coop['re_stuck_rate'] * 100:.1f}%`) "
                f"| **Quãng đường tiết kiệm (ước lượng):** `{coop['saved_m_total']:.2f} m`",
            ]
        )
    return "\n".join(lines)


def evaluate_generalization_gate(
    baseline_summaries: Sequence[dict[str, Any]],
    candidate_summaries: Sequence[dict[str, Any]],
) -> str:
    """Compare baseline vs candidate aggregated summaries and flag potential overfitting."""
    def _key(item: dict[str, Any]) -> tuple[str, str, int]:
        return (str(item["map_name"]), str(item["scenario"]), int(item["n_robots"]))

    base_map = {_key(x): x for x in baseline_summaries}
    cand_map = {_key(x): x for x in candidate_summaries}
    common = sorted(set(base_map) & set(cand_map))
    if not common:
        return "No matching (map, scenario, n_robots) configurations found to compare."

    lines = [
        "## Generalization Gate (Baseline vs Candidate)",
        "",
        "| Cấu hình | Hoàn thành (Δ) | Stuck TB (Δ) | Va chạm | Trạng thái |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    regressions = 0
    improvements = 0
    for k in common:
        b = base_map[k]
        c = cand_map[k]
        d_comp = (float(c["completion_rate"]) - float(b["completion_rate"])) * 100.0
        d_stuck = float(c["avg_stuck"]) - float(b["avg_stuck"])
        coll = int(c["total_collisions"])
        if coll > 0 or d_comp < -5.0 or d_stuck > 2.5:
            status = "**OVERFIT WARNING / REGRESSION**"
            regressions += 1
        elif d_comp > 2.0 or d_stuck < -1.0:
            status = "**PASS (improved)**"
            improvements += 1
        else:
            status = "NEUTRAL"
        lines.append(
            f"| `{k[0]}`, `{k[1]}`, R={k[2]} | "
            f"{b['completion_rate'] * 100:.1f}% → {c['completion_rate'] * 100:.1f}% ({d_comp:+.1f}%) | "
            f"{b['avg_stuck']:.2f} → {c['avg_stuck']:.2f} ({d_stuck:+.2f}) | "
            f"{coll} | {status} |"
        )

    lines.append("")
    if regressions > 0:
        lines.append(
            f"**Kết luận:** REJECT ({regressions} cấu hình tụt giảm / nguy cơ overfit)."
        )
    elif improvements > 0:
        lines.append(
            f"**Kết luận:** ACCEPT ({improvements} cấu hình cải thiện, 0 tụt giảm)."
        )
    else:
        lines.append("**Kết luận:** NEUTRAL (không khác biệt rõ rệt).")
    return "\n".join(lines)


def default_profiles_path() -> Path:
    return DEFAULT_FLEET_PROFILES_PATH


def planner_from_str(name: str) -> PlannerType:
    norm = name.strip().lower()
    if norm in ("a*", "astar"):
        return PlannerType.ASTAR
    if norm == "dijkstra":
        return PlannerType.DIJKSTRA
    raise ValueError(f"Unsupported planner: {name!r}")
