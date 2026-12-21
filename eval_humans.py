"""CLI tool for evaluating human navigation algorithms and human-to-robot impact."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from core.human_eval import (
    HumanEvalConfig,
    aggregate_human_evals,
    default_holdout_suite,
    evaluate_human_gate,
    format_human_eval_markdown,
    run_human_eval,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate human navigation smoothness, safety, and impact on robot fleet."
    )
    parser.add_argument(
        "--map",
        default="config/maps/vie_restaurant.json",
        help="Map path (default: config/maps/vie_restaurant.json)",
    )
    parser.add_argument(
        "--scenario",
        default="rush_hour",
        choices=["normal", "rush_hour"],
        help="Scenario preset (default: rush_hour)",
    )
    parser.add_argument(
        "--robots",
        type=int,
        default=8,
        help="Robot fleet size (default: 8)",
    )
    parser.add_argument(
        "--roaming",
        type=int,
        default=None,
        help="Override roaming people count (default: preset value)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        help="Random seeds to average over (default: 1 2 3)",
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
        "--compare-no-roaming",
        action="store_true",
        help="Also run with roaming=0 to measure the Oracle Gap caused by roaming people",
    )
    parser.add_argument(
        "--holdout-suite",
        action="store_true",
        help="Run the fixed held-out validation suite (unseen seeds 101..103)",
    )
    parser.add_argument(
        "--export-json",
        default=None,
        help="Optional path to save aggregated human-eval JSON",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare baseline vs candidate human-eval JSONs using the safety/overfit gate",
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
        base_data = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        cand_data = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        base_list = base_data if isinstance(base_data, list) else [base_data]
        cand_list = cand_data if isinstance(cand_data, list) else [cand_data]
        print(evaluate_human_gate(base_list, cand_list))
        return 0

    summaries: list[dict] = []
    if args.holdout_suite:
        for map_path, scenario, n_robots, seeds in default_holdout_suite():
            runs = []
            for seed in seeds:
                cfg = HumanEvalConfig(
                    map_path=map_path,
                    scenario=scenario,
                    n_robots=n_robots,
                    duration_s=args.duration,
                    drain_s=args.drain,
                    seed=seed,
                )
                r = run_human_eval(cfg)
                runs.append(r)
                print(
                    f"[holdout] {r.map_name} {scenario} R={n_robots} roam={r.roaming_people} "
                    f"seed={seed}: comp={r.completion_rate * 100:.1f}% "
                    f"stuck={r.total_stuck_events} (P={r.robot_stuck_by_person}) "
                    f"jitter={r.human_jitter_rate * 100:.2f}% "
                    f"intr(PR={r.person_robot_intrusions}, PT={r.person_table_intrusions})"
                )
            summaries.append(aggregate_human_evals(runs))
    else:
        roam_modes = [args.roaming, 0] if args.compare_no_roaming else [args.roaming]
        for roam in roam_modes:
            runs = []
            for seed in args.seeds:
                cfg = HumanEvalConfig(
                    map_path=args.map,
                    scenario=args.scenario,
                    n_robots=args.robots,
                    roaming_people=roam,
                    duration_s=args.duration,
                    drain_s=args.drain,
                    seed=seed,
                )
                r = run_human_eval(cfg)
                runs.append(r)
                print(
                    f"[eval] {r.map_name} {args.scenario} R={args.robots} roam={r.roaming_people} "
                    f"seed={seed}: comp={r.completion_rate * 100:.1f}% "
                    f"stuck={r.total_stuck_events} (P={r.robot_stuck_by_person}) "
                    f"jitter={r.human_jitter_rate * 100:.2f}% "
                    f"intr(PR={r.person_robot_intrusions}, PT={r.person_table_intrusions})"
                )
            summaries.append(aggregate_human_evals(runs))

    print("\n" + format_human_eval_markdown(summaries))
    _write_optional(args.export_json, json.dumps(summaries, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
