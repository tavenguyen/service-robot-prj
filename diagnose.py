"""CLI tool for map-agnostic algorithmic diagnostics and anti-leakage evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from core.diagnostics import (
    HOLDOUT_SUITE,
    aggregate_spatial_diagnoses,
    default_profiles_path,
    evaluate_generalization_gate,
    format_diagnosis_markdown,
    format_profile_diagnostics_markdown,
    planner_from_str,
    run_spatial_diagnosis,
)
from core.metrics import BenchmarkConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze fleet profiles, stuck root causes, and Dev/Held-Out generalization."
    )
    parser.add_argument(
        "--profiles",
        default=None,
        help=f"Analyze cached fleet profiles JSON (e.g. {default_profiles_path()})",
    )
    parser.add_argument(
        "--map",
        default="config/maps/vie_restaurant.json",
        help="Map path for deep spatial diagnosis",
    )
    parser.add_argument(
        "--scenario",
        default="normal",
        choices=["normal", "rush_hour"],
        help="Scenario preset (default: normal)",
    )
    parser.add_argument(
        "--robots",
        type=int,
        default=8,
        help="Fleet size R for deep diagnosis (default: 8)",
    )
    parser.add_argument(
        "--planner",
        default="A*",
        help="Planner: A* or Dijkstra (default: A*)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Seeds to aggregate (default: 1 2 3)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=60.0,
        help="Load phase duration in sim seconds (default: 60)",
    )
    parser.add_argument(
        "--drain",
        type=float,
        default=100.0,
        help="Drain phase duration in sim seconds (default: 100)",
    )
    parser.add_argument(
        "--cooperative-replan",
        action="store_true",
        help="Enable cooperative shared-belief detour replanning during diagnosis",
    )
    parser.add_argument(
        "--holdout-suite",
        action="store_true",
        help="Run the fixed held-out validation suite (unseen seeds/scenarios)",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to export aggregated diagnosis JSON",
    )
    parser.add_argument(
        "--export-md",
        default=None,
        help="Optional path to export Markdown report",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare baseline vs candidate diagnosis JSONs using the generalization gate",
    )
    return parser


def _write_optional(path_str: str | None, content: str) -> None:
    if not path_str:
        return
    path = Path(path_str)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.compare is not None:
        base_path, cand_path = Path(args.compare[0]), Path(args.compare[1])
        base_data = json.loads(base_path.read_text(encoding="utf-8"))
        cand_data = json.loads(cand_path.read_text(encoding="utf-8"))
        base_list = base_data if isinstance(base_data, list) else [base_data]
        cand_list = cand_data if isinstance(cand_data, list) else [cand_data]
        md = evaluate_generalization_gate(base_list, cand_list)
        print(md)
        _write_optional(args.export_md, md + "\n")
        return 0

    if args.profiles is not None:
        md = format_profile_diagnostics_markdown(args.profiles)
        print(md)
        _write_optional(args.export_md, md + "\n")
        return 0

    planner = planner_from_str(args.planner)
    if args.holdout_suite:
        summaries: list[dict] = []
        md_sections: list[str] = []
        for map_path, scenario, n_robots, seeds in HOLDOUT_SUITE:
            runs = []
            for seed in seeds:
                cfg = BenchmarkConfig(
                    map_path=map_path,
                    scenario=scenario,
                    n_robots=n_robots,
                    duration_s=args.duration,
                    drain_s=args.drain,
                    planner=planner,
                    enable_traffic_cost=True,
                    enable_cooperative_replan=args.cooperative_replan,
                    lidar_noise=True,
                    seed=seed,
                )
                d = run_spatial_diagnosis(cfg)
                runs.append(d)
                print(
                    f"[holdout] {d.map_name} {scenario} R={n_robots} seed={seed}: "
                    f"delivered={d.orders_delivered}/{d.orders_created} "
                    f"stuck={d.stuck_events} coll={d.collisions}"
                )
            summary = aggregate_spatial_diagnoses(runs)
            summaries.append(summary)
            md_sections.append(format_diagnosis_markdown(summary))
        md = "\n\n---\n\n".join(md_sections)
        print("\n" + md)
        _write_optional(args.export_json, json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")
        _write_optional(args.export_md, md + "\n")
        return 0

    runs = []
    for seed in args.seeds:
        cfg = BenchmarkConfig(
            map_path=args.map,
            scenario=args.scenario,
            n_robots=args.robots,
            duration_s=args.duration,
            drain_s=args.drain,
            planner=planner,
            enable_traffic_cost=True,
            enable_cooperative_replan=args.cooperative_replan,
            lidar_noise=True,
            seed=seed,
        )
        d = run_spatial_diagnosis(cfg)
        runs.append(d)
        print(
            f"[diag] {d.map_name} {args.scenario} R={args.robots} seed={seed}: "
            f"delivered={d.orders_delivered}/{d.orders_created} "
            f"stuck={d.stuck_events} coll={d.collisions}"
        )

    summary = aggregate_spatial_diagnoses(runs)
    md = format_diagnosis_markdown(summary)
    print("\n" + md)
    _write_optional(args.export_json, json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    _write_optional(args.export_md, md + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
