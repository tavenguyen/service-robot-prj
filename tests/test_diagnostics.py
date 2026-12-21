"""Unit tests for core.diagnostics (congestion dips, root causes, and generalization gate)."""

from __future__ import annotations

from core.diagnostics import (
    ROOT_CAUSES,
    aggregate_spatial_diagnoses,
    analyze_fleet_profile,
    evaluate_generalization_gate,
    format_diagnosis_markdown,
    run_spatial_diagnosis,
)
from core.fleet_optimizer import CandidateFleetMetrics, FleetProfile
from core.metrics import BenchmarkConfig


def _cand(
    n_robots: int,
    comp: float,
    wait_s: float,
    stuck: float,
    dist: float,
    step_ms: float = 8.0,
) -> CandidateFleetMetrics:
    return CandidateFleetMetrics(
        n_robots=n_robots,
        seeds=3,
        completion_rate=comp,
        avg_delivered=12.0 * comp,
        avg_orders_created=12.0,
        avg_uncompleted=12.0 * (1.0 - comp),
        avg_wait_s=wait_s,
        avg_stuck=stuck,
        avg_dist_per_order=dist,
        total_collisions=0,
        avg_step_ms=step_ms,
        score=0.0,
    )


def test_analyze_fleet_profile_detects_congestion_dip() -> None:
    profile = FleetProfile(
        map_hash="abc123",
        map_name="vie_restaurant.json",
        n_max=20,
        scenario="normal",
        planner="A*",
        seeds=(1, 2, 3),
        duration_s=60.0,
        drain_s=100.0,
        recommended_robots=4,
        candidates=(
            _cand(4, 0.97, 74.0, 2.3, 24.8),
            _cand(6, 0.81, 77.0, 7.3, 36.0),
            _cand(8, 0.81, 79.8, 8.7, 34.9, step_ms=25.0),
            _cand(13, 0.86, 68.0, 4.7, 31.5),
        ),
        updated_at="2026-12-21T00:00:00Z",
        git_commit="test",
    )
    diag = analyze_fleet_profile(profile)
    assert 4 in diag.pareto_robots
    assert 13 in diag.pareto_robots
    assert len(diag.congestion_dips) >= 1
    assert any(d.curr_r == 6 for d in diag.congestion_dips)
    assert diag.high_cpu_robots == (8,)


def test_run_spatial_diagnosis_collects_root_causes_and_breakdown() -> None:
    cfg = BenchmarkConfig(
        map_path="config/maps/default_map.json",
        scenario="normal",
        n_robots=4,
        duration_s=20.0,
        drain_s=30.0,
        lidar_noise=False,
        seed=1,
    )
    d = run_spatial_diagnosis(cfg)
    assert set(d.root_causes.keys()) == set(ROOT_CAUSES)
    assert d.orders_created >= 0
    assert d.wait_breakdown.cook_s >= 0.0
    summary = aggregate_spatial_diagnoses([d])
    md = format_diagnosis_markdown(summary)
    assert "Phân loại nguyên nhân" in md
    assert "Heatmap" in md


def test_generalization_gate_flags_overfit_when_holdout_regresses() -> None:
    base = [
        {
            "map_name": "vie_restaurant.json",
            "scenario": "normal",
            "n_robots": 8,
            "completion_rate": 0.80,
            "avg_stuck": 8.0,
            "total_collisions": 0,
        },
        {
            "map_name": "default_map.json",
            "scenario": "rush_hour",
            "n_robots": 8,
            "completion_rate": 1.00,
            "avg_stuck": 3.0,
            "total_collisions": 0,
        },
    ]
    cand_overfit = [
        {
            "map_name": "vie_restaurant.json",
            "scenario": "normal",
            "n_robots": 8,
            "completion_rate": 0.95,
            "avg_stuck": 3.0,
            "total_collisions": 0,
        },
        {
            "map_name": "default_map.json",
            "scenario": "rush_hour",
            "n_robots": 8,
            "completion_rate": 0.85,
            "avg_stuck": 9.0,
            "total_collisions": 0,
        },
    ]
    report = evaluate_generalization_gate(base, cand_overfit)
    assert "OVERFIT WARNING" in report
    assert "REJECT" in report
