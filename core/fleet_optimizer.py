"""Multi-seed optimal fleet size (R*) finder with content-hashed map caching."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.map_io import compute_parking_slots, map_from_dict, map_to_dict
from core.metrics import (
    BenchmarkConfig,
    BenchmarkResult,
    ScenarioPreset,
    _current_git_commit,
    run_benchmark,
)
from core.models import PARKING_SLOT_SPACING, MenuItem, PlannerType, RestaurantMap
from core.occupancy_grid import GlobalOccupancyGrid

DEFAULT_FLEET_PROFILES_PATH: Path = Path("config/fleet_profiles.json")
FLEET_PROFILE_VERSION: int = 1
DEFAULT_OPTIMIZER_SEEDS: tuple[int, ...] = (1, 2, 3)
DEFAULT_OPTIMIZER_DURATION_S: float = 60.0
DEFAULT_OPTIMIZER_DRAIN_S: float = 100.0


@dataclass(frozen=True, slots=True)
class CandidateFleetMetrics:
    """Aggregated multi-seed KPIs and composite score for one candidate fleet size."""

    n_robots: int
    seeds: int
    completion_rate: float
    avg_delivered: float
    avg_orders_created: float
    avg_uncompleted: float
    avg_wait_s: float
    avg_stuck: float
    avg_dist_per_order: float
    total_collisions: int
    avg_step_ms: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateFleetMetrics:
        return cls(
            n_robots=int(data["n_robots"]),
            seeds=int(data["seeds"]),
            completion_rate=float(data["completion_rate"]),
            avg_delivered=float(data["avg_delivered"]),
            avg_orders_created=float(data["avg_orders_created"]),
            avg_uncompleted=float(data["avg_uncompleted"]),
            avg_wait_s=float(data["avg_wait_s"]),
            avg_stuck=float(data["avg_stuck"]),
            avg_dist_per_order=float(data["avg_dist_per_order"]),
            total_collisions=int(data["total_collisions"]),
            avg_step_ms=float(data["avg_step_ms"]),
            score=float(data["score"]),
        )


@dataclass(frozen=True, slots=True)
class FleetProfile:
    """Cached optimal fleet sizing profile for a specific map content fingerprint."""

    map_hash: str
    map_name: str
    n_max: int
    scenario: str
    planner: str
    seeds: tuple[int, ...]
    duration_s: float
    drain_s: float
    recommended_robots: int
    candidates: tuple[CandidateFleetMetrics, ...]
    updated_at: str
    git_commit: str
    profile_version: int = FLEET_PROFILE_VERSION

    @property
    def best_candidate(self) -> CandidateFleetMetrics | None:
        for cand in self.candidates:
            if cand.n_robots == self.recommended_robots:
                return cand
        return self.candidates[0] if self.candidates else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_hash": self.map_hash,
            "map_name": self.map_name,
            "n_max": self.n_max,
            "scenario": self.scenario,
            "planner": self.planner,
            "seeds": list(self.seeds),
            "duration_s": self.duration_s,
            "drain_s": self.drain_s,
            "recommended_robots": self.recommended_robots,
            "candidates": [c.to_dict() for c in self.candidates],
            "updated_at": self.updated_at,
            "git_commit": self.git_commit,
            "profile_version": self.profile_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FleetProfile:
        return cls(
            map_hash=str(data["map_hash"]),
            map_name=str(data.get("map_name", "")),
            n_max=int(data["n_max"]),
            scenario=str(data.get("scenario", ScenarioPreset.NORMAL.value)),
            planner=str(data.get("planner", PlannerType.ASTAR.value)),
            seeds=tuple(int(s) for s in data.get("seeds", (1,))),
            duration_s=float(data.get("duration_s", DEFAULT_OPTIMIZER_DURATION_S)),
            drain_s=float(data.get("drain_s", DEFAULT_OPTIMIZER_DRAIN_S)),
            recommended_robots=int(data["recommended_robots"]),
            candidates=tuple(
                CandidateFleetMetrics.from_dict(item) for item in data.get("candidates", ())
            ),
            updated_at=str(data.get("updated_at", "")),
            git_commit=str(data.get("git_commit", "unknown")),
            profile_version=int(data.get("profile_version", FLEET_PROFILE_VERSION)),
        )


def compute_map_fingerprint(rmap: RestaurantMap) -> str:
    """Compute a deterministic 16-char SHA-256 fingerprint of map geometry and parking spacing."""
    payload = {
        "map": map_to_dict(rmap),
        "parking_spacing": round(PARKING_SLOT_SPACING, 4),
        "profile_version": FLEET_PROFILE_VERSION,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def compute_usable_n_max(rmap: RestaurantMap) -> int:
    """Return usable parking slot count matching TaskScheduler.n_max."""
    grid = GlobalOccupancyGrid(rmap)
    raw_slots = compute_parking_slots(
        rmap.kitchen.parking_zone,
        PARKING_SLOT_SPACING,
        rmap.kitchen.pickup_waypoints,
    )
    return sum(1 for slot in raw_slots if grid.is_world_point_free(slot.x, slot.y))


def default_candidate_robot_counts(n_max: int) -> list[int]:
    """Generate a compact, well-spaced list of candidate fleet sizes within [1, n_max]."""
    if n_max <= 0:
        return []
    if n_max <= 6:
        return list(range(1, n_max + 1))

    fractions = (0.20, 0.30, 0.40, 0.50, 0.65, 0.85, 1.00)
    raw = [max(2, min(n_max, int(round(n_max * frac)))) for frac in fractions]
    deduped = sorted(set(raw))
    # Keep at most 6 well-spread candidates for fast optimization.
    if len(deduped) > 6:
        step = (len(deduped) - 1) / 5.0
        deduped = sorted({deduped[int(round(i * step))] for i in range(6)})
    return deduped


def score_fleet_candidate(results: Sequence[BenchmarkResult]) -> CandidateFleetMetrics:
    """Aggregate multi-seed benchmark runs for one fleet size and compute composite score."""
    if not results:
        raise ValueError("results must not be empty")

    n = len(results)
    n_robots = results[0].n_robots
    avg_delivered = sum(r.orders_delivered for r in results) / n
    avg_created = sum(r.orders_created for r in results) / n
    avg_uncompleted = sum(r.uncompleted_orders_after_drain for r in results) / n
    completion_rate = avg_delivered / avg_created if avg_created > 0.0 else 0.0

    waits = [r.avg_table_wait_s for r in results if r.avg_table_wait_s > 0.0]
    avg_wait_s = sum(waits) / len(waits) if waits else 0.0
    avg_stuck = sum(r.stuck_events for r in results) / n
    avg_dist = sum(r.distance_per_order_m for r in results) / n
    total_collisions = sum(r.collision_robot_robot + r.collision_robot_person for r in results)
    avg_step_ms = sum(r.avg_step_ms for r in results) / n

    score = (
        100.0 * completion_rate
        - 0.35 * avg_wait_s
        - 1.0 * avg_stuck
        - 0.20 * avg_dist
        - 0.50 * n_robots
        - 50.0 * total_collisions
    )

    return CandidateFleetMetrics(
        n_robots=n_robots,
        seeds=n,
        completion_rate=round(completion_rate, 4),
        avg_delivered=round(avg_delivered, 2),
        avg_orders_created=round(avg_created, 2),
        avg_uncompleted=round(avg_uncompleted, 2),
        avg_wait_s=round(avg_wait_s, 2),
        avg_stuck=round(avg_stuck, 2),
        avg_dist_per_order=round(avg_dist, 2),
        total_collisions=total_collisions,
        avg_step_ms=round(avg_step_ms, 2),
        score=round(score, 2),
    )


def _profile_cache_key(map_hash: str, scenario: str) -> str:
    return f"{map_hash}:{scenario.strip().lower()}"


def _read_cache_store(cache_path: Path) -> dict[str, Any]:
    if not cache_path.exists():
        return {"version": FLEET_PROFILE_VERSION, "profiles": {}}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": FLEET_PROFILE_VERSION, "profiles": {}}
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        return {"version": FLEET_PROFILE_VERSION, "profiles": {}}
    return data


def load_fleet_profile(
    rmap: RestaurantMap,
    *,
    scenario: str = ScenarioPreset.NORMAL.value,
    cache_path: Path | str = DEFAULT_FLEET_PROFILES_PATH,
) -> FleetProfile | None:
    """Return cached FleetProfile if map content hash matches, else None."""
    path = Path(cache_path)
    store = _read_cache_store(path)
    map_hash = compute_map_fingerprint(rmap)
    key = _profile_cache_key(map_hash, scenario)
    raw = store["profiles"].get(key)
    if not isinstance(raw, dict):
        return None
    try:
        profile = FleetProfile.from_dict(raw)
    except (KeyError, TypeError, ValueError):
        return None
    if profile.map_hash != map_hash or profile.profile_version != FLEET_PROFILE_VERSION:
        return None
    return profile


def save_fleet_profile(
    profile: FleetProfile,
    *,
    cache_path: Path | str = DEFAULT_FLEET_PROFILES_PATH,
) -> Path:
    """Persist FleetProfile atomically into the shared JSON profile cache."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    store = _read_cache_store(path)
    store["version"] = FLEET_PROFILE_VERSION
    key = _profile_cache_key(profile.map_hash, profile.scenario)
    store["profiles"][key] = profile.to_dict()

    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(store, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)
    return path


def _run_eval_worker(payload: tuple[dict[str, Any], dict[str, Any], str]) -> BenchmarkResult:
    """Top-level picklable worker for Windows ProcessPoolExecutor."""
    cfg_dict, map_dict, menu_path = payload
    rmap = map_from_dict(map_dict)
    cfg = BenchmarkConfig(
        map_path=cfg_dict["map_path"],
        menu_path=menu_path,
        scenario=cfg_dict["scenario"],
        n_robots=int(cfg_dict["n_robots"]),
        duration_s=float(cfg_dict["duration_s"]),
        drain_s=float(cfg_dict["drain_s"]),
        planner=PlannerType(cfg_dict["planner"]),
        enable_traffic_cost=bool(cfg_dict["enable_traffic_cost"]),
        lidar_noise=bool(cfg_dict["lidar_noise"]),
        seed=int(cfg_dict["seed"]),
    )
    return run_benchmark(cfg, rmap=rmap)


def find_optimal_fleet_size(
    rmap: RestaurantMap,
    *,
    map_name: str = "map.json",
    menu_path: Path | str = "config/menu.json",
    menu_items: Sequence[MenuItem] | None = None,
    scenario: str = ScenarioPreset.NORMAL.value,
    planner: PlannerType = PlannerType.ASTAR,
    seeds: Sequence[int] = DEFAULT_OPTIMIZER_SEEDS,
    candidates: Sequence[int] | None = None,
    duration_s: float = DEFAULT_OPTIMIZER_DURATION_S,
    drain_s: float = DEFAULT_OPTIMIZER_DRAIN_S,
    enable_traffic_cost: bool = True,
    lidar_noise: bool = True,
    max_workers: int | None = None,
    save_to_cache: bool = True,
    cache_path: Path | str = DEFAULT_FLEET_PROFILES_PATH,
    progress_callback: Callable[[int, int, BenchmarkResult], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> FleetProfile:
    """Run a multi-seed sweep across candidate robot counts and return the optimal FleetProfile."""
    n_max = compute_usable_n_max(rmap)
    map_hash = compute_map_fingerprint(rmap)
    norm_scenario = scenario.strip().lower()
    seed_tuple = tuple(int(s) for s in seeds) if seeds else (1,)

    if candidates is None:
        cand_counts = default_candidate_robot_counts(n_max)
    else:
        cand_counts = sorted({max(1, min(n_max, int(c))) for c in candidates}) if n_max > 0 else []

    if not cand_counts:
        profile = FleetProfile(
            map_hash=map_hash,
            map_name=map_name,
            n_max=n_max,
            scenario=norm_scenario,
            planner=planner.value,
            seeds=seed_tuple,
            duration_s=float(duration_s),
            drain_s=float(drain_s),
            recommended_robots=0,
            candidates=(),
            updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            git_commit=_current_git_commit(),
        )
        if save_to_cache:
            save_fleet_profile(profile, cache_path=cache_path)
        return profile

    tasks: list[tuple[int, int]] = [
        (n_robots, seed) for n_robots in cand_counts for seed in seed_tuple
    ]
    total_tasks = len(tasks)
    completed = 0
    grouped: dict[int, list[BenchmarkResult]] = defaultdict(list)

    resolved_workers = (
        min(total_tasks, max(1, (os.cpu_count() or 2) - 1))
        if max_workers is None
        else max(1, min(total_tasks, int(max_workers)))
    )

    if resolved_workers == 1 or menu_items is not None:
        for n_robots, seed in tasks:
            if cancel_check is not None and cancel_check():
                raise InterruptedError("Fleet optimization cancelled")
            cfg = BenchmarkConfig(
                map_path=map_name,
                menu_path=str(menu_path),
                scenario=norm_scenario,
                n_robots=n_robots,
                duration_s=duration_s,
                drain_s=drain_s,
                planner=planner,
                enable_traffic_cost=enable_traffic_cost,
                lidar_noise=lidar_noise,
                seed=seed,
            )
            res = run_benchmark(cfg, rmap=rmap, menu_items=menu_items)
            grouped[n_robots].append(res)
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total_tasks, res)
    else:
        map_dict = map_to_dict(rmap)
        payloads = [
            (
                {
                    "map_path": map_name,
                    "scenario": norm_scenario,
                    "n_robots": n_robots,
                    "duration_s": duration_s,
                    "drain_s": drain_s,
                    "planner": planner.value,
                    "enable_traffic_cost": enable_traffic_cost,
                    "lidar_noise": lidar_noise,
                    "seed": seed,
                },
                map_dict,
                str(menu_path),
            )
            for n_robots, seed in tasks
        ]
        with ProcessPoolExecutor(max_workers=resolved_workers) as executor:
            futures = {executor.submit(_run_eval_worker, p): p[0]["n_robots"] for p in payloads}
            for fut in as_completed(futures):
                if cancel_check is not None and cancel_check():
                    for pending in futures:
                        pending.cancel()
                    raise InterruptedError("Fleet optimization cancelled")
                res = fut.result()
                grouped[int(futures[fut])].append(res)
                completed += 1
                if progress_callback is not None:
                    progress_callback(completed, total_tasks, res)

    scored = [score_fleet_candidate(grouped[n_robots]) for n_robots in cand_counts if grouped[n_robots]]
    best = max(scored, key=lambda c: (c.score, -c.n_robots))

    profile = FleetProfile(
        map_hash=map_hash,
        map_name=map_name,
        n_max=n_max,
        scenario=norm_scenario,
        planner=planner.value,
        seeds=seed_tuple,
        duration_s=float(duration_s),
        drain_s=float(drain_s),
        recommended_robots=best.n_robots,
        candidates=tuple(scored),
        updated_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=_current_git_commit(),
    )
    if save_to_cache:
        save_fleet_profile(profile, cache_path=cache_path)
    return profile


def format_fleet_profile_table(profile: FleetProfile) -> str:
    """Format a FleetProfile's candidate comparison table as Markdown."""
    headers = [
        "R",
        "completion%",
        "delivered",
        "uncompleted",
        "avg_wait_s",
        "stuck",
        "dist/order",
        "coll",
        "step_ms",
        "score",
        "note",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for c in profile.candidates:
        note = "**R***" if c.n_robots == profile.recommended_robots else ""
        row = [
            str(c.n_robots),
            f"{c.completion_rate * 100.0:.1f}%",
            f"{c.avg_delivered:.1f}/{c.avg_orders_created:.1f}",
            f"{c.avg_uncompleted:.1f}",
            f"{c.avg_wait_s:.2f}",
            f"{c.avg_stuck:.2f}",
            f"{c.avg_dist_per_order:.2f}",
            str(c.total_collisions),
            f"{c.avg_step_ms:.2f}",
            f"{c.score:.2f}",
            note,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)
