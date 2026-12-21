"""Unit tests for core.human_eval (3 metric groups and safety/anti-leakage gate)."""

from __future__ import annotations

from core.human_eval import (
    HumanEvalConfig,
    aggregate_human_evals,
    evaluate_human_gate,
    format_human_eval_markdown,
    run_human_eval,
)


def test_run_human_eval_collects_all_three_metric_groups() -> None:
    cfg = HumanEvalConfig(
        map_path="config/maps/default_map.json",
        scenario="normal",
        n_robots=4,
        roaming_people=2,
        duration_s=20.0,
        drain_s=35.0,
        lidar_noise=False,
        seed=1,
    )
    res = run_human_eval(cfg)
    assert res.groups_spawned >= 1
    assert res.person_table_intrusions == 0
    assert res.robot_yield_to_person_steps >= 0
    assert 0.0 <= res.human_jitter_rate <= 1.0
    assert 0.0 <= res.polite_yield_rate <= 1.0

    summary = aggregate_human_evals([res])
    md = format_human_eval_markdown([summary])
    assert "Human Navigation & Robot-Impact Summary" in md
    assert "P-T intr" in md


def test_evaluate_human_gate_rejects_table_intrusion_or_regression() -> None:
    base = [
        {
            "map_name": "vie_restaurant.json",
            "scenario": "rush_hour",
            "n_robots": 8,
            "roaming_people": 8,
            "human_jitter_pct": 12.0,
            "robot_stuck_by_person_avg": 4.0,
            "person_robot_intrusions_total": 2,
            "person_table_intrusions_total": 0,
            "completion_rate": 0.60,
            "total_stuck_avg": 12.0,
            "collisions_rr_total": 0,
        }
    ]
    bad_table = [
        {
            **base[0],
            "person_table_intrusions_total": 1,
            "completion_rate": 0.90,
            "robot_stuck_by_person_avg": 0.0,
        }
    ]
    report = evaluate_human_gate(base, bad_table)
    assert "REJECT" in report
