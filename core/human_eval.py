"""Evaluation engine for human navigation quality and human-to-robot impact."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from core.diagnostics import HOLDOUT_SUITE
from core.map_io import load_map
from core.menu_io import load_menu
from core.metrics import _resolve_preset, generate_customer_workload
from core.models import (
    SIM_DT,
    DishStatus,
    PersonState,
    PlannerType,
    RobotState,
)
from core.task_scheduler import TaskScheduler


@dataclass(frozen=True, slots=True)
class HumanEvalConfig:
    """Configuration for a single headless human-navigation evaluation run."""

    map_path: str = "config/maps/vie_restaurant.json"
    menu_path: str = "config/menu.json"
    scenario: str = "rush_hour"
    n_robots: int = 8
    roaming_people: int | None = None
    duration_s: float = 60.0
    drain_s: float = 100.0
    planner: PlannerType = PlannerType.ASTAR
    enable_traffic_cost: bool = True
    lidar_noise: bool = True
    seed: int = 1


@dataclass(frozen=True, slots=True)
class HumanEvalResult:
    """Metrics covering human comfort/safety and impact on robot fleet performance."""

    map_name: str
    scenario: str
    n_robots: int
    roaming_people: int
    seed: int

    # Group 1: Human comfort & safety
    groups_spawned: int
    groups_exited: int
    stuck_customers_after_drain: int
    avg_enter_time_s: float
    avg_exit_time_s: float
    human_replans: int
    human_jitter_rate: float
    person_robot_intrusions: int
    person_table_intrusions: int

    # Group 2: Impact on robots
    robot_yield_to_person_steps: int
    robot_stuck_by_person: int
    polite_yield_rate: float
    orders_created: int
    orders_delivered: int
    completion_rate: float
    total_stuck_events: int
    collisions_rr: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _unit_vec(vx: float, vy: float) -> tuple[float, float] | None:
    mag = math.hypot(vx, vy)
    if mag <= 0.05:
        return None
    return (vx / mag, vy / mag)


def _is_robot_blocked_by_person(sched: TaskScheduler, robot: Any) -> bool:
    for p in sched.all_people():
        if p.state in (PersonState.SEATED_WAITING, PersonState.EATING, PersonState.EXITED):
            continue
        if math.hypot(p.x - robot.x, p.y - robot.y) <= 0.9:
            return True
    return False


def run_human_eval(config: HumanEvalConfig) -> HumanEvalResult:
    """Run one headless simulation measuring human smoothness, safety, and robot impact."""
    preset = _resolve_preset(config.scenario)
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
        duration_s=config.duration_s,
        interval_s=preset.interval_s,
        min_dishes=preset.min_dishes,
        max_dishes=preset.max_dishes,
    )

    sched = TaskScheduler(
        rmap,
        menu_items,
        lidar_noise=config.lidar_noise,
        enable_traffic_cost=config.enable_traffic_cost,
        rng=np.random.default_rng(config.seed),
    )
    for _ in range(min(int(config.n_robots), sched.n_max)):
        sched.add_robot(config.planner)
    if roaming_count > 0:
        sched.set_roaming_people_count(roaming_count)

    # Human lifecycle timestamps
    person_enter_start: dict[str, float] = {}
    person_seated_at: dict[str, float] = {}
    person_exit_start: dict[str, float] = {}
    enter_times: list[float] = []
    exit_times: list[float] = []
    prev_person_state: dict[str, PersonState] = {}
    prev_person_dir: dict[str, tuple[float, float]] = {}

    jitter_steps = 0
    moving_person_steps = 0
    person_robot_intrusions = 0
    person_table_intrusions = 0

    # Robot-human interaction trackers
    robot_yield_to_person_steps = 0
    robot_stuck_by_person = 0
    total_stuck_events = 0
    prev_stuck: dict[str, int] = {}
    collisions_rr = 0

    # Polite yield: when a moving person is within 1.6m of a DELIVERING_FOOD robot
    polite_opportunities = 0
    polite_yields = 0

    groups_spawned = 0
    seen_group_ids: set[int] = set()
    event_idx = 0
    max_steps = int(math.ceil((config.duration_s + config.drain_s) / SIM_DT))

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
                groups_spawned += 1
                seen_group_ids.add(grp.group_id)
                items = [menu_by_id[mid] for mid in ev.menu_item_ids if mid in menu_by_id]
                if items:
                    sched.pending_table_orders[tid] = items

        sched.step(SIM_DT, debug_robot_id="")
        now = sched.sim_time
        active_people = sched.all_people()

        # --- Group 1: Human comfort, smoothness & safety ---
        for p in active_people:
            st = p.state
            prev_st = prev_person_state.get(p.id)
            if not p.is_roaming:
                if prev_st is None and st == PersonState.ENTERING:
                    person_enter_start[p.id] = now
                elif prev_st == PersonState.ENTERING and st == PersonState.SEATED_WAITING:
                    person_seated_at[p.id] = now
                    if p.id in person_enter_start:
                        enter_times.append(now - person_enter_start[p.id])
                elif prev_st in (PersonState.SEATED_WAITING, PersonState.EATING) and (
                    st == PersonState.EXITING
                ):
                    person_exit_start[p.id] = now
                elif (
                    prev_st == PersonState.EXITING
                    and st == PersonState.EXITED
                    and p.id in person_exit_start
                ):
                    exit_times.append(now - person_exit_start[p.id])
                prev_person_state[p.id] = st

            if st in (PersonState.SEATED_WAITING, PersonState.EATING, PersonState.EXITED):
                prev_person_dir.pop(p.id, None)
                continue

            # Jitter check (sudden > 60 deg turn between consecutive ticks)
            cur_dir = _unit_vec(p.vx, p.vy)
            if cur_dir is not None:
                moving_person_steps += 1
                p_dir = prev_person_dir.get(p.id)
                if p_dir is not None:
                    dot = cur_dir[0] * p_dir[0] + cur_dir[1] * p_dir[1]
                    if dot < 0.5:  # cos(60 deg) = 0.5
                        jitter_steps += 1
                prev_person_dir[p.id] = cur_dir

            # Table-bounds intrusion check (strictly 0 expected)
            for tbl in rmap.tables:
                if tbl.contains_point(p.x, p.y, pad=-0.02):
                    person_table_intrusions += 1
                    break

            # Person-robot intrusion & polite yield check
            for r in sched.robots:
                dx = p.x - r.x
                dy = p.y - r.y
                dist = math.hypot(dx, dy)
                if dist < (p.radius + r.radius - 0.02):
                    person_robot_intrusions += 1
                if (
                    r.state == RobotState.DELIVERING_FOOD
                    and dist <= 1.6
                    and cur_dir is not None
                    and dist > 1e-6
                ):
                    polite_opportunities += 1
                    # Person is yielding if moving away from or tangentially to the robot.
                    radial_dot = (p.vx * dx + p.vy * dy) / dist
                    if radial_dot >= -0.05:
                        polite_yields += 1

        # --- Group 2: Human impact on robots ---
        moving_people = [
            p
            for p in active_people
            if p.state not in (PersonState.SEATED_WAITING, PersonState.EATING, PersonState.EXITED)
        ]
        for r in sched.robots:
            is_moving_state = r.state in (
                RobotState.MOVING_TO_TABLE_ORDER,
                RobotState.RETURNING_TO_PICKUP,
                RobotState.AT_PICKUP_COUNTER,
                RobotState.DELIVERING_FOOD,
            )
            if is_moving_state and math.hypot(r.vx, r.vy) <= 0.05:
                fwd_x, fwd_y = math.cos(r.theta), math.sin(r.theta)
                for p in moving_people:
                    dx = p.x - r.x
                    dy = p.y - r.y
                    if math.hypot(dx, dy) <= 0.9 and (dx * fwd_x + dy * fwd_y) >= -0.1:
                        robot_yield_to_person_steps += 1
                        break

            prev_sc = prev_stuck.get(r.id, 0)
            if r.stuck_replan_count > prev_sc:
                delta = r.stuck_replan_count - prev_sc
                total_stuck_events += delta
                if _is_robot_blocked_by_person(sched, r):
                    robot_stuck_by_person += delta
            prev_stuck[r.id] = r.stuck_replan_count

        for i, ra in enumerate(sched.robots):
            for rb in sched.robots[i + 1 :]:
                if math.hypot(ra.x - rb.x, ra.y - rb.y) < (ra.radius + rb.radius - 0.01):
                    collisions_rr += 1

        if (
            sched.sim_time >= config.duration_s
            and event_idx >= len(workload)
            and not sched.active_orders()
            and not sched.pending_table_orders
            and not sched.customer_flow.groups
        ):
            break

    still_active_groups = len(sched.customer_flow.groups)
    groups_exited = max(0, groups_spawned - still_active_groups)
    stuck_customers = sum(
        1
        for p in sched.customer_flow.active_people()
        if p.state in (PersonState.ENTERING, PersonState.EXITING)
    )
    orders_created = len(sched.orders)
    orders_delivered = sum(1 for o in sched.orders if o.status == DishStatus.DELIVERED)
    comp_rate = orders_delivered / orders_created if orders_created > 0 else 0.0
    jitter_rate = jitter_steps / moving_person_steps if moving_person_steps > 0 else 0.0
    polite_rate = polite_yields / polite_opportunities if polite_opportunities > 0 else 0.0

    return HumanEvalResult(
        map_name=config.map_path.replace("\\", "/").split("/")[-1],
        scenario=config.scenario,
        n_robots=len(sched.robots),
        roaming_people=roaming_count,
        seed=config.seed,
        groups_spawned=groups_spawned,
        groups_exited=groups_exited,
        stuck_customers_after_drain=stuck_customers,
        avg_enter_time_s=round(sum(enter_times) / len(enter_times), 2) if enter_times else 0.0,
        avg_exit_time_s=round(sum(exit_times) / len(exit_times), 2) if exit_times else 0.0,
        human_replans=sched.customer_flow.replan_count,
        human_jitter_rate=round(jitter_rate, 4),
        person_robot_intrusions=person_robot_intrusions,
        person_table_intrusions=person_table_intrusions,
        robot_yield_to_person_steps=robot_yield_to_person_steps,
        robot_stuck_by_person=robot_stuck_by_person,
        polite_yield_rate=round(polite_rate, 4),
        orders_created=orders_created,
        orders_delivered=orders_delivered,
        completion_rate=round(comp_rate, 4),
        total_stuck_events=total_stuck_events,
        collisions_rr=collisions_rr,
    )


def aggregate_human_evals(results: Sequence[HumanEvalResult]) -> dict[str, Any]:
    """Aggregate multi-seed HumanEvalResult records into one summary dict."""
    if not results:
        raise ValueError("results must not be empty")
    n = len(results)
    avg = lambda fn: round(sum(fn(r) for r in results) / n, 2)  # noqa: E731
    return {
        "map_name": results[0].map_name,
        "scenario": results[0].scenario,
        "n_robots": results[0].n_robots,
        "roaming_people": results[0].roaming_people,
        "seeds": [r.seed for r in results],
        "groups_spawned_avg": avg(lambda r: r.groups_spawned),
        "groups_exited_avg": avg(lambda r: r.groups_exited),
        "stuck_customers_avg": avg(lambda r: r.stuck_customers_after_drain),
        "avg_enter_time_s": avg(lambda r: r.avg_enter_time_s),
        "avg_exit_time_s": avg(lambda r: r.avg_exit_time_s),
        "human_replans_avg": avg(lambda r: r.human_replans),
        "human_jitter_pct": round(100.0 * sum(r.human_jitter_rate for r in results) / n, 2),
        "person_robot_intrusions_total": sum(r.person_robot_intrusions for r in results),
        "person_table_intrusions_total": sum(r.person_table_intrusions for r in results),
        "robot_yield_steps_avg": avg(lambda r: r.robot_yield_to_person_steps),
        "robot_stuck_by_person_avg": avg(lambda r: r.robot_stuck_by_person),
        "polite_yield_pct": round(100.0 * sum(r.polite_yield_rate for r in results) / n, 1),
        "completion_rate": round(sum(r.completion_rate for r in results) / n, 4),
        "total_stuck_avg": avg(lambda r: r.total_stuck_events),
        "collisions_rr_total": sum(r.collisions_rr for r in results),
    }


def format_human_eval_markdown(summaries: Sequence[dict[str, Any]]) -> str:
    """Format aggregated human-evaluation summaries as a compact Markdown table."""
    lines = [
        "### Human Navigation & Robot-Impact Summary",
        "",
        "| Config | Enter/Exit (s) | Replans | Jitter% | P-R intr | P-T intr | "
        "Yield steps | R-stuck(P) | Polite% | Completion | Total Stuck | Coll |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        label = (
            f"{s['map_name']}, {s['scenario']}, R={s['n_robots']}, roam={s['roaming_people']}"
        )
        lines.append(
            f"| `{label}` | {s['avg_enter_time_s']:.1f} / {s['avg_exit_time_s']:.1f} | "
            f"{s['human_replans_avg']:.1f} | {s['human_jitter_pct']:.2f}% | "
            f"{s['person_robot_intrusions_total']} | {s['person_table_intrusions_total']} | "
            f"{s['robot_yield_steps_avg']:.1f} | {s['robot_stuck_by_person_avg']:.2f} | "
            f"{s['polite_yield_pct']:.1f}% | {s['completion_rate'] * 100.0:.1f}% | "
            f"{s['total_stuck_avg']:.2f} | {s['collisions_rr_total']} |"
        )
    return "\n".join(lines)


def evaluate_human_gate(
    baseline_summaries: Sequence[dict[str, Any]],
    candidate_summaries: Sequence[dict[str, Any]],
) -> str:
    """Compare baseline vs candidate human-nav evaluations with strict safety & overfit checks."""
    def _key(s: dict[str, Any]) -> tuple[str, str, int, int]:
        return (
            str(s["map_name"]),
            str(s["scenario"]),
            int(s["n_robots"]),
            int(s["roaming_people"]),
        )

    bmap = {_key(x): x for x in baseline_summaries}
    cmap = {_key(x): x for x in candidate_summaries}
    common = sorted(set(bmap) & set(cmap))
    if not common:
        return "No matching human-eval configurations found to compare."

    lines = [
        "## Human Navigation Generalization Gate",
        "",
        "| Config | P-T intr | Jitter% (Δ) | R-stuck(P) (Δ) | Completion (Δ) | Total Stuck (Δ) | Status |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    rejections = 0
    improvements = 0
    for k in common:
        b, c = bmap[k], cmap[k]
        pt = int(c["person_table_intrusions_total"])
        d_jit = float(c["human_jitter_pct"]) - float(b["human_jitter_pct"])
        d_rsp = float(c["robot_stuck_by_person_avg"]) - float(b["robot_stuck_by_person_avg"])
        d_comp = (float(c["completion_rate"]) - float(b["completion_rate"])) * 100.0
        d_stuck = float(c["total_stuck_avg"]) - float(b["total_stuck_avg"])
        pr_worse = int(c["person_robot_intrusions_total"]) > int(
            b["person_robot_intrusions_total"]
        ) + 5
        coll = int(c["collisions_rr_total"])

        if pt > 0 or coll > 0 or pr_worse or d_comp < -5.0 or d_stuck > 2.5:
            status = "**REJECT / REGRESSION**"
            rejections += 1
        elif d_comp > 2.0 or d_rsp < -0.5 or d_jit < -0.5 or d_stuck < -1.0:
            status = "**PASS (improved)**"
            improvements += 1
        else:
            status = "NEUTRAL"

        lines.append(
            f"| `{k[0]}`, `{k[1]}`, R={k[2]}, roam={k[3]} | {pt} | "
            f"{b['human_jitter_pct']:.2f}%→{c['human_jitter_pct']:.2f}% ({d_jit:+.2f}) | "
            f"{b['robot_stuck_by_person_avg']:.2f}→{c['robot_stuck_by_person_avg']:.2f} ({d_rsp:+.2f}) | "
            f"{b['completion_rate'] * 100:.1f}%→{c['completion_rate'] * 100:.1f}% ({d_comp:+.1f}%) | "
            f"{b['total_stuck_avg']:.2f}→{c['total_stuck_avg']:.2f} ({d_stuck:+.2f}) | {status} |"
        )

    lines.append("")
    if rejections > 0:
        lines.append(f"**Kết luận:** REJECT ({rejections} cấu hình vi phạm / tụt giảm).")
    elif improvements > 0:
        lines.append(f"**Kết luận:** ACCEPT ({improvements} cấu hình cải thiện, 0 vi phạm).")
    else:
        lines.append("**Kết luận:** NEUTRAL.")
    return "\n".join(lines)


def default_holdout_suite() -> tuple[tuple[str, str, int, tuple[int, ...]], ...]:
    return HOLDOUT_SUITE
