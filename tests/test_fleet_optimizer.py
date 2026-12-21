"""Unit tests for core.fleet_optimizer (map fingerprint, cache invalidation, and R* sweep)."""

from __future__ import annotations

import copy
from pathlib import Path

from core.fleet_optimizer import (
    CandidateFleetMetrics,
    FleetProfile,
    compute_map_fingerprint,
    default_candidate_robot_counts,
    find_optimal_fleet_size,
    format_fleet_profile_table,
    load_fleet_profile,
    save_fleet_profile,
)
from core.map_io import load_map, save_map
from core.models import Wall


def test_map_fingerprint_changes_on_geometry_edit_and_is_stable_across_reloads(
    tmp_path: Path,
) -> None:
    rmap = load_map("config/maps/default_map.json")
    h1 = compute_map_fingerprint(rmap)

    # Saving and reloading the identical map must produce the exact same fingerprint.
    resaved = tmp_path / "copy_map.json"
    save_map(rmap, resaved)
    h2 = compute_map_fingerprint(load_map(resaved))
    assert h1 == h2

    # Editing geometry (adding a wall or moving a table) must invalidate the fingerprint.
    edited = copy.deepcopy(rmap)
    edited.walls.append(Wall(5.0, 5.0, 0.5, 0.5))
    h3 = compute_map_fingerprint(edited)
    assert h3 != h1

    edited_table = copy.deepcopy(rmap)
    edited_table.tables[0].move_by(0.2, 0.0)
    h4 = compute_map_fingerprint(edited_table)
    assert h4 != h1


def test_fleet_profile_cache_hit_and_invalidation(tmp_path: Path) -> None:
    cache_file = tmp_path / "fleet_profiles.json"
    rmap = load_map("config/maps/default_map.json")
    assert load_fleet_profile(rmap, cache_path=cache_file) is None

    map_hash = compute_map_fingerprint(rmap)
    cand = CandidateFleetMetrics(
        n_robots=6,
        seeds=3,
        completion_rate=0.92,
        avg_delivered=11.0,
        avg_orders_created=12.0,
        avg_uncompleted=1.0,
        avg_wait_s=55.0,
        avg_stuck=2.0,
        avg_dist_per_order=28.0,
        total_collisions=0,
        avg_step_ms=4.5,
        score=62.15,
    )
    profile = FleetProfile(
        map_hash=map_hash,
        map_name="default_map.json",
        n_max=12,
        scenario="normal",
        planner="A*",
        seeds=(1, 2, 3),
        duration_s=60.0,
        drain_s=100.0,
        recommended_robots=6,
        candidates=(cand,),
        updated_at="2026-12-21T00:00:00Z",
        git_commit="abc1234",
    )
    save_fleet_profile(profile, cache_path=cache_file)

    loaded = load_fleet_profile(rmap, scenario="normal", cache_path=cache_file)
    assert loaded is not None
    assert loaded.recommended_robots == 6
    assert loaded.map_hash == map_hash
    assert load_fleet_profile(rmap, scenario="rush_hour", cache_path=cache_file) is None

    # Mutating the map must cause a cache miss.
    edited = copy.deepcopy(rmap)
    edited.walls.append(Wall(2.0, 2.0, 0.3, 0.3))
    assert load_fleet_profile(edited, scenario="normal", cache_path=cache_file) is None


def test_default_candidate_robot_counts_within_bounds() -> None:
    assert default_candidate_robot_counts(0) == []
    assert default_candidate_robot_counts(1) == [1]
    assert default_candidate_robot_counts(4) == [1, 2, 3, 4]
    c12 = default_candidate_robot_counts(12)
    assert 2 <= len(c12) <= 6
    assert all(1 <= r <= 12 for r in c12)
    assert c12 == sorted(set(c12))
    c20 = default_candidate_robot_counts(20)
    assert 2 <= len(c20) <= 6
    assert all(1 <= r <= 20 for r in c20)
    assert c20 == sorted(set(c20))


def test_find_optimal_fleet_size_end_to_end_and_cache(tmp_path: Path) -> None:
    cache_file = tmp_path / "fleet_profiles.json"
    rmap = load_map("config/maps/default_map.json")
    progress_calls: list[tuple[int, int]] = []

    profile = find_optimal_fleet_size(
        rmap,
        map_name="default_map.json",
        scenario="normal",
        seeds=(1,),
        candidates=(2, 4),
        duration_s=15.0,
        drain_s=25.0,
        lidar_noise=False,
        max_workers=1,
        save_to_cache=True,
        cache_path=cache_file,
        progress_callback=lambda done, total, _res: progress_calls.append((done, total)),
    )

    assert profile.recommended_robots in (2, 4)
    assert len(profile.candidates) == 2
    assert progress_calls == [(1, 2), (2, 2)]

    cached = load_fleet_profile(rmap, scenario="normal", cache_path=cache_file)
    assert cached is not None
    assert cached.recommended_robots == profile.recommended_robots
    table = format_fleet_profile_table(cached)
    assert "**R***" in table
