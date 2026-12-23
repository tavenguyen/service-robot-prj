"""Headless CLI benchmark tool for comparing restaurant robot navigation algorithms."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from core.fleet_optimizer import (
    DEFAULT_FLEET_PROFILES_PATH,
    DEFAULT_OPTIMIZER_DRAIN_S,
    DEFAULT_OPTIMIZER_DURATION_S,
    find_optimal_fleet_size,
    format_fleet_profile_table,
    load_fleet_profile,
)
from core.map_io import load_map
from core.metrics import (
    BenchmarkConfig,
    BenchmarkResult,
    ScenarioPreset,
    aggregate_by_config,
    export_results_csv,
    export_results_json,
    format_markdown_table,
    run_benchmark,
)
from core.models import PlannerType


def _parse_planner(value: str) -> PlannerType:
    norm = value.strip().lower()
    if norm in ("a*", "astar"):
        return PlannerType.ASTAR
    if norm == "dijkstra":
        return PlannerType.DIJKSTRA
    raise argparse.ArgumentTypeError(f"Unsupported planner {value!r}; use A* or Dijkstra")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run realistic headless A/B benchmarks for restaurant_robot_sim."
    )
    parser.add_argument(
        "--map",
        default="config/maps/vie_restaurant.json",
        help="Path to restaurant map JSON (default: config/maps/vie_restaurant.json)",
    )
    parser.add_argument(
        "--menu",
        default="config/menu.json",
        help="Path to menu JSON (default: config/menu.json)",
    )
    parser.add_argument(
        "--scenario",
        default=ScenarioPreset.NORMAL.value,
        choices=[p.value for p in ScenarioPreset],
        help="Workload preset: normal or rush_hour (default: normal)",
    )
    parser.add_argument(
        "--robots",
        type=int,
        nargs="+",
        default=None,
        help="One or more robot fleet sizes to test (default: 10, or auto-sweep for --find-optimal)",
    )
    parser.add_argument(
        "--roaming",
        type=int,
        default=None,
        help="Override roaming people count (default: preset value)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Load phase duration in sim seconds (default: preset value)",
    )
    parser.add_argument(
        "--drain",
        type=float,
        default=None,
        help="Drain phase duration in sim seconds (default: preset value)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=None,
        help="Customer wave interval in sim seconds (default: preset value)",
    )
    parser.add_argument(
        "--planners",
        type=_parse_planner,
        nargs="+",
        default=[PlannerType.ASTAR],
        help="Planners to compare: A* Dijkstra (default: A*)",
    )
    parser.add_argument(
        "--compare-traffic-cost",
        action="store_true",
        help="Run both traffic-cost ON and OFF for each planner/fleet size",
    )
    parser.add_argument(
        "--no-traffic-cost",
        action="store_true",
        help="Disable soft traffic cost map (ignored if --compare-traffic-cost is set)",
    )
    parser.add_argument(
        "--compare-cooperative-replan",
        action="store_true",
        help="Run both cooperative-replan OFF and ON for each planner/fleet size",
    )
    parser.add_argument(
        "--cooperative-replan",
        action="store_true",
        help="Enable cooperative shared-belief detour replanning (ignored if --compare-cooperative-replan is set)",
    )
    parser.add_argument(
        "--no-lidar-noise",
        action="store_true",
        help="Disable realistic LiDAR Gaussian noise",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1],
        help="Random seeds to average over (default: 1)",
    )
    parser.add_argument(
        "--export-csv",
        default=None,
        help="Optional path to save per-seed KPIs as CSV",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to save summary and per-seed KPIs as JSON",
    )
    parser.add_argument(
        "--find-optimal",
        action="store_true",
        help="Find optimal robot count R* for the map (uses content-hash cache unless --force)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore cached fleet profile and re-run optimization when --find-optimal is set",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker processes for --find-optimal (default: auto)",
    )
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_FLEET_PROFILES_PATH),
        help=f"Fleet profile cache JSON path (default: {DEFAULT_FLEET_PROFILES_PATH})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.find_optimal:
        rmap = load_map(args.map)
        map_name = Path(args.map).name
        if not args.force:
            cached = load_fleet_profile(rmap, scenario=args.scenario, cache_path=args.cache_path)
            if cached is not None:
                print(
                    f"[cache hit] {map_name} (hash={cached.map_hash}, n_max={cached.n_max}, "
                    f"scenario={cached.scenario}) -> R* = {cached.recommended_robots} robots"
                )
                print()
                print(format_fleet_profile_table(cached))
                return 0

        def _on_progress(done: int, total: int, res: BenchmarkResult) -> None:
            print(
                f"[{done}/{total}] R={res.n_robots} seed={res.seed}: "
                f"delivered={res.orders_delivered}/{res.orders_created} "
                f"wait={res.avg_table_wait_s}s stuck={res.stuck_events} "
                f"coll={res.collision_robot_robot + res.collision_robot_person}"
            )

        candidates = args.robots
        profile = find_optimal_fleet_size(
            rmap,
            map_name=map_name,
            menu_path=args.menu,
            scenario=args.scenario,
            planner=args.planners[0],
            seeds=args.seeds,
            candidates=candidates,
            duration_s=DEFAULT_OPTIMIZER_DURATION_S if args.duration is None else args.duration,
            drain_s=DEFAULT_OPTIMIZER_DRAIN_S if args.drain is None else args.drain,
            enable_traffic_cost=not args.no_traffic_cost,
            lidar_noise=not args.no_lidar_noise,
            max_workers=args.workers,
            save_to_cache=True,
            cache_path=args.cache_path,
            progress_callback=_on_progress,
        )
        print(
            f"\n[optimal] {map_name} (hash={profile.map_hash}, n_max={profile.n_max}, "
            f"scenario={profile.scenario}) -> Recommended R* = {profile.recommended_robots} robots"
        )
        print(f"Saved cache -> {args.cache_path}\n")
        print(format_fleet_profile_table(profile))
        return 0
    if args.compare_traffic_cost:
        tc_modes = [True, False]
    elif args.no_traffic_cost:
        tc_modes = [False]
    else:
        tc_modes = [True]

    if args.compare_cooperative_replan:
        cr_modes = [False, True]
    elif args.cooperative_replan:
        cr_modes = [True]
    else:
        cr_modes = [False]

    robot_counts = args.robots if args.robots is not None else [10]
    results: list[BenchmarkResult] = []
    for n_robots in robot_counts:
        for planner in args.planners:
            for tc in tc_modes:
                for cr in cr_modes:
                    for seed in args.seeds:
                        cfg = BenchmarkConfig(
                            map_path=args.map,
                            menu_path=args.menu,
                            scenario=args.scenario,
                            n_robots=n_robots,
                            roaming_people=args.roaming,
                            duration_s=args.duration,
                            drain_s=args.drain,
                            order_interval_s=args.interval,
                            planner=planner,
                            enable_traffic_cost=tc,
                            enable_cooperative_replan=cr,
                            lidar_noise=not args.no_lidar_noise,
                            seed=seed,
                        )
                        res = run_benchmark(cfg)
                        results.append(res)
                        print(
                            f"[done] {res.planner} TC={'ON' if tc else 'OFF'} "
                            f"CR={'ON' if cr else 'OFF'} "
                            f"R={res.n_robots} seed={seed}: "
                            f"delivered={res.orders_delivered}/{res.orders_created} "
                            f"tables={res.tables_served} avg_wait={res.avg_table_wait_s}s "
                            f"dist={res.distance_per_order_m}m "
                            f"stuck={res.stuck_events} sw={res.shortcut_switches} "
                            f"coll_rr={res.collision_robot_robot} "
                            f"step={res.avg_step_ms}ms (wall={res.wall_time_s}s)"
                        )

    print("\n### Benchmark Summary\n")
    print(format_markdown_table(aggregate_by_config(results)))

    if args.export_csv:
        export_results_csv(results, args.export_csv)
        print(f"\nSaved CSV: {args.export_csv}")
    if args.export_json:
        export_results_json(results, args.export_json)
        print(f"Saved JSON: {args.export_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
