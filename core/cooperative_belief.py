"""Cooperative shared dynamic belief map and replanning hysteresis config."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from core.lidar import LidarScan
from core.models import (
    Point2D,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.occupancy_grid import CELL_FREE, GlobalOccupancyGrid


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field_name} must be an integer >= 1, got {value!r}")


@dataclass(frozen=True, slots=True)
class CooperativeReplanConfig:
    """Parameters governing cooperative belief updates and detour shortcutting."""

    belief_cell_size_m: float = 0.40
    freshness_window_s: float = 4.0
    eval_cooldown_s: float = 2.0
    min_detour_ratio: float = 1.25
    min_detour_excess_m: float = 1.5
    min_saving_m: float = 1.2
    min_saving_ratio: float = 0.15
    switch_penalty_m: float = 0.8
    heading_turn_penalty_m: float = 0.5
    staleness_risk_penalty_m: float = 1.0
    max_switches_per_task: int = 2
    max_evals_per_step: int = 1
    re_stuck_monitor_s: float = 5.0
    ray_sample_step_m: float = 0.35
    ray_hit_backoff_m: float = 0.35
    min_traversal_speed_mps: float = 0.15
    require_other_observer: bool = True

    def __post_init__(self) -> None:
        _require_positive_finite(self.belief_cell_size_m, "belief_cell_size_m")
        _require_positive_finite(self.freshness_window_s, "freshness_window_s")
        _require_non_negative_finite(self.eval_cooldown_s, "eval_cooldown_s")
        _require_positive_finite(self.min_detour_ratio, "min_detour_ratio")
        _require_non_negative_finite(self.min_detour_excess_m, "min_detour_excess_m")
        _require_non_negative_finite(self.min_saving_m, "min_saving_m")
        _require_non_negative_finite(self.min_saving_ratio, "min_saving_ratio")
        _require_non_negative_finite(self.switch_penalty_m, "switch_penalty_m")
        _require_non_negative_finite(self.heading_turn_penalty_m, "heading_turn_penalty_m")
        _require_non_negative_finite(self.staleness_risk_penalty_m, "staleness_risk_penalty_m")
        _require_positive_int(self.max_switches_per_task, "max_switches_per_task")
        _require_positive_int(self.max_evals_per_step, "max_evals_per_step")
        _require_non_negative_finite(self.re_stuck_monitor_s, "re_stuck_monitor_s")
        _require_positive_finite(self.ray_sample_step_m, "ray_sample_step_m")
        _require_non_negative_finite(self.ray_hit_backoff_m, "ray_hit_backoff_m")
        _require_non_negative_finite(self.min_traversal_speed_mps, "min_traversal_speed_mps")


class SharedBeliefMap:
    """Coarse shared belief grid updated strictly from robot LiDAR scans and traversal."""

    def __init__(
        self,
        static_grid: GlobalOccupancyGrid,
        config: CooperativeReplanConfig | None = None,
    ) -> None:
        self.config: CooperativeReplanConfig = (
            config if config is not None else CooperativeReplanConfig()
        )
        self.width: float = static_grid.width
        self.height: float = static_grid.height
        self.cell_size: float = self.config.belief_cell_size_m
        self.cols: int = max(1, int(math.ceil(self.width / self.cell_size)))
        self.rows: int = max(1, int(math.ceil(self.height / self.cell_size)))

        # A coarse cell is traversable if at least one fine static cell inside it is free.
        self._static_free: np.ndarray = np.zeros((self.rows, self.cols), dtype=bool)
        fine_res = static_grid.resolution
        fine_free = static_grid.grid == CELL_FREE
        for fr in range(static_grid.rows):
            cy = (fr + 0.5) * fine_res
            br = min(self.rows - 1, max(0, int(math.floor(cy / self.cell_size))))
            for fc in range(static_grid.cols):
                if fine_free[fr, fc]:
                    cx = (fc + 0.5) * fine_res
                    bc = min(self.cols - 1, max(0, int(math.floor(cx / self.cell_size))))
                    self._static_free[br, bc] = True

        self.last_free_time: np.ndarray = np.full((self.rows, self.cols), -np.inf, dtype=np.float32)
        self.last_coop_free_time: np.ndarray = np.full(
            (self.rows, self.cols), -np.inf, dtype=np.float32
        )
        self.last_blocked_time: np.ndarray = np.full(
            (self.rows, self.cols), -np.inf, dtype=np.float32
        )
        self.last_blocked_obs_idx: np.ndarray = np.full((self.rows, self.cols), -1, dtype=np.int32)
        self.last_observer_idx: np.ndarray = np.full((self.rows, self.cols), -1, dtype=np.int32)
        self._observer_to_idx: dict[str, int] = {}

        # Precompute unit sample distances up to a typical LiDAR max range (resized on demand).
        self._cached_max_range: float = 0.0
        self._sample_dists: np.ndarray = np.empty((1, 0), dtype=np.float64)

    def _observer_index(self, observer_id: str) -> int:
        idx = self._observer_to_idx.get(observer_id)
        if idx is None:
            idx = len(self._observer_to_idx)
            self._observer_to_idx[observer_id] = idx
        return idx

    def _ensure_sample_dists(self, max_range: float) -> np.ndarray:
        if max_range > self._cached_max_range + 1e-6 or self._sample_dists.size == 0:
            step = self.config.ray_sample_step_m
            dists = np.arange(step, max_range + 1e-9, step, dtype=np.float64)
            self._sample_dists = dists[None, :]
            self._cached_max_range = max_range
        return self._sample_dists

    def world_to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """Map world (x, y) to coarse belief cell (row, col), or None if out of bounds."""
        if not (0.0 <= x <= self.width and 0.0 <= y <= self.height):
            return None
        col = min(self.cols - 1, max(0, int(math.floor(x / self.cell_size))))
        row = min(self.rows - 1, max(0, int(math.floor(y / self.cell_size))))
        return (row, col)

    def reset(self) -> None:
        """Clear all dynamic observation timestamps and observer IDs."""
        self.last_free_time.fill(-np.inf)
        self.last_coop_free_time.fill(-np.inf)
        self.last_blocked_time.fill(-np.inf)
        self.last_blocked_obs_idx.fill(-1)
        self.last_observer_idx.fill(-1)
        self._observer_to_idx.clear()

    def record_blocked_zone(
        self,
        x: float,
        y: float,
        sim_time: float,
        observer_id: str,
        *,
        radius_m: float = 0.45,
    ) -> None:
        """Mark coarse cells within radius_m of (x, y) as recently blocked."""
        obs_idx = self._observer_index(observer_id)
        t_val = np.float32(sim_time)
        c0 = max(0, int(math.floor((x - radius_m) / self.cell_size)))
        c1 = min(self.cols, int(math.floor((x + radius_m) / self.cell_size)) + 1)
        r0 = max(0, int(math.floor((y - radius_m) / self.cell_size)))
        r1 = min(self.rows, int(math.floor((y + radius_m) / self.cell_size)) + 1)
        r_sq = radius_m * radius_m
        for r in range(r0, r1):
            cy = (r + 0.5) * self.cell_size
            dy = cy - y
            for c in range(c0, c1):
                if not self._static_free[r, c]:
                    continue
                cx = (c + 0.5) * self.cell_size
                dx = cx - x
                in_zone = dx * dx + dy * dy <= r_sq or (
                    abs(dx) <= 0.5 * self.cell_size and abs(dy) <= 0.5 * self.cell_size
                )
                if in_zone and t_val >= self.last_blocked_time[r, c]:
                    self.last_blocked_time[r, c] = t_val
                    self.last_blocked_obs_idx[r, c] = obs_idx
                    self.last_observer_idx[r, c] = obs_idx

    def update_from_scan(
        self,
        scan: LidarScan,
        sim_time: float,
        observer_id: str,
    ) -> None:
        """Mark traversable cells along free LiDAR ray prefixes as freshly observed."""
        if scan.ranges.size == 0:
            return
        max_r = float(np.max(scan.ranges))
        if max_r <= self.config.ray_hit_backoff_m:
            return

        sample_dists = self._ensure_sample_dists(max_r)
        # Stop strictly before physical hit points so obstacles/behind-hits are never cleared.
        max_free = np.where(
            scan.hits,
            np.maximum(0.0, scan.ranges - self.config.ray_hit_backoff_m),
            scan.ranges,
        )
        valid_mask = sample_dists <= max_free[:, None]
        if not np.any(valid_mask):
            return

        dx = np.cos(scan.world_angles)[:, None]
        dy = np.sin(scan.world_angles)[:, None]
        xs = scan.origin_x + dx * sample_dists
        ys = scan.origin_y + dy * sample_dists

        vx = xs[valid_mask]
        vy = ys[valid_mask]
        in_bounds = (vx >= 0.0) & (vx <= self.width) & (vy >= 0.0) & (vy <= self.height)
        if not np.any(in_bounds):
            return

        inv_cell = 1.0 / self.cell_size
        cols = np.clip((vx[in_bounds] * inv_cell).astype(np.int32), 0, self.cols - 1)
        rows = np.clip((vy[in_bounds] * inv_cell).astype(np.int32), 0, self.rows - 1)
        static_ok = self._static_free[rows, cols]
        if not np.any(static_ok):
            return

        rows = rows[static_ok]
        cols = cols[static_ok]
        obs_idx = self._observer_index(observer_id)
        t_val = np.float32(sim_time)
        self.last_free_time[rows, cols] = t_val
        self.last_observer_idx[rows, cols] = obs_idx
        coop_mask = self.last_blocked_obs_idx[rows, cols] != obs_idx
        if np.any(coop_mask):
            self.last_coop_free_time[rows[coop_mask], cols[coop_mask]] = t_val

    def update_from_traversal(
        self,
        x: float,
        y: float,
        speed_mps: float,
        sim_time: float,
        observer_id: str,
    ) -> None:
        """Mark the cell occupied by a moving robot as freshly cleared."""
        if speed_mps < self.config.min_traversal_speed_mps:
            return
        cell = self.world_to_cell(x, y)
        if cell is None:
            return
        r, c = cell
        if not self._static_free[r, c]:
            return
        obs_idx = self._observer_index(observer_id)
        t_val = np.float32(sim_time)
        self.last_free_time[r, c] = t_val
        self.last_observer_idx[r, c] = obs_idx
        if int(self.last_blocked_obs_idx[r, c]) != obs_idx:
            self.last_coop_free_time[r, c] = t_val

    def has_fresh_clearance(
        self,
        blocked_points: Sequence[Point2D],
        sim_time: float,
        *,
        exclude_observer_id: str | None = None,
    ) -> tuple[bool, float]:
        """Return (is_fresh_clear, max_staleness_ratio) for all given blocked points.

        A point is freshly clear when its cell's `last_free_time` is strictly newer
        than `last_blocked_time`, within `freshness_window_s`, and (when configured)
        observed by a robot other than `exclude_observer_id`.
        """
        if not blocked_points:
            return (False, 1.0)

        cfg = self.config
        free_grid = self.last_coop_free_time if cfg.require_other_observer else self.last_free_time
        max_staleness = 0.0
        for pt in blocked_points:
            cell = self.world_to_cell(pt.x, pt.y)
            if cell is None:
                return (False, 1.0)
            r, c = cell
            t_free = float(free_grid[r, c])
            t_blk = float(self.last_blocked_time[r, c])
            if not math.isfinite(t_free) or t_free <= t_blk:
                return (False, 1.0)
            age = sim_time - t_free
            if age < 0.0 or age > cfg.freshness_window_s:
                return (False, 1.0)
            staleness = min(1.0, max(0.0, age / cfg.freshness_window_s))
            if staleness > max_staleness:
                max_staleness = staleness
        return (True, max_staleness)
