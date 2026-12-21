"""Headless CLI benchmark tool for comparing restaurant robot navigation algorithms."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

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
        default=[10],
        help="One or more robot fleet sizes to test (default: 10)",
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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.compare_traffic_cost:
        tc_modes = [True, False]
    elif args.no_traffic_cost:
        tc_modes = [False]
    else:
        tc_modes = [True]

    results: list[BenchmarkResult] = []
    for n_robots in args.robots:
        for planner in args.planners:
            for tc in tc_modes:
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
                        lidar_noise=not args.no_lidar_noise,
                        seed=seed,
                    )
                    res = run_benchmark(cfg)
                    results.append(res)
                    print(
                        f"[done] {res.planner} TC={'ON' if tc else 'OFF'} "
                        f"R={res.n_robots} seed={seed}: "
                        f"delivered={res.orders_delivered}/{res.orders_created} "
                        f"tables={res.tables_served} avg_wait={res.avg_table_wait_s}s "
                        f"stuck={res.stuck_events} coll_rr={res.collision_robot_robot} "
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
