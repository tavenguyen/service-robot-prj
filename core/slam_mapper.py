"""2D Log-Odds SLAM occupancy mapper and frontier-based explorer."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from core.global_planners import PlanResult, plan_astar
from core.lidar import LidarScan
from core.models import (
    DEFAULT_RESOLUTION,
    INFLATION_RADIUS,
    SAFETY_BRAKE_DISTANCE,
    Point2D,
    RestaurantMap,
    _require_non_negative_finite,
    _require_positive_finite,
)
from core.occupancy_grid import CELL_FREE, CELL_OCCUPIED, GlobalOccupancyGrid

CELL_UNKNOWN: int = 2

LOG_ODDS_FREE: float = -0.4
LOG_ODDS_OCC: float = 0.85
LOG_ODDS_MIN: float = -5.0
LOG_ODDS_MAX: float = 5.0

THRESH_OCCUPIED: float = 0.6
THRESH_FREE: float = -0.4

_SCAN_MATCH_MIN_OCCUPIED: int = 20
_SCAN_MATCH_DXY: tuple[float, ...] = (-0.1, 0.0, 0.1)
_SCAN_MATCH_DTHETA: tuple[float, ...] = (-0.05, 0.0, 0.05)

_UNREACHABLE_SKIP_RADIUS_M: float = 0.45
_UNREACHABLE_TTL_SEC: float = 30.0
EXPLORE_INFLATION_M: float = max(INFLATION_RADIUS, SAFETY_BRAKE_DISTANCE + 0.02)


@dataclass(frozen=True, slots=True)
class SlamMetrics:
    """Quality and progress metrics comparing a SLAM map to ground truth."""

    coverage_pct: float
    precision: float
    recall: float
    iou: float
    elapsed_sec: float = 0.0
    stop_reason: str = ""


def _circular_dilate(mask: np.ndarray, radius_m: float, resolution: float) -> np.ndarray:
    """Pure-NumPy circular binary dilation using offset stamps."""
    if radius_m <= 0.0:
        return mask.copy()

    rows, cols = mask.shape
    radius_cells = int(math.ceil(radius_m / resolution))
    if radius_cells <= 0:
        return mask.copy()

    r2 = (radius_m / resolution) ** 2
    offsets: list[tuple[int, int]] = []
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc <= r2 + 1e-9:
                offsets.append((dr, dc))

    out = np.zeros_like(mask, dtype=bool)
    for dr, dc in offsets:
        src_r0 = max(0, -dr)
        src_r1 = min(rows, rows - dr)
        src_c0 = max(0, -dc)
        src_c1 = min(cols, cols - dc)
        if src_r0 >= src_r1 or src_c0 >= src_c1:
            continue
        dst_r0 = src_r0 + dr
        dst_r1 = src_r1 + dr
        dst_c0 = src_c0 + dc
        dst_c1 = src_c1 + dc
        out[dst_r0:dst_r1, dst_c0:dst_c1] |= mask[src_r0:src_r1, src_c0:src_c1]
    return out


def _bresenham(r0: int, c0: int, r1: int, c1: int) -> list[tuple[int, int]]:
    """Return grid cells along the integer Bresenham line from (r0, c0) to (r1, c1)."""
    cells: list[tuple[int, int]] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 >= r0 else -1
    sc = 1 if c1 >= c0 else -1
    err = dc - dr
    r, c = r0, c0

    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


class SlamMapper:
    """2D Log-Odds occupancy mapper with optional scan matching and frontier exploration."""

    def __init__(
        self,
        rmap: RestaurantMap,
        *,
        resolution: float = DEFAULT_RESOLUTION,
        use_scan_matching: bool = False,
        min_cluster_size: int = 5,
    ) -> None:
        _require_positive_finite(resolution, "resolution")
        if isinstance(min_cluster_size, bool) or not isinstance(min_cluster_size, int) or min_cluster_size < 1:
            raise ValueError(f"min_cluster_size must be an integer >= 1, got {min_cluster_size!r}")

        self.rmap: RestaurantMap = rmap
        self.resolution: float = float(resolution)
        self.width: float = rmap.width
        self.height: float = rmap.height
        self.cols: int = max(1, int(round(rmap.width / self.resolution)))
        self.rows: int = max(1, int(round(rmap.height / self.resolution)))
        self.use_scan_matching: bool = bool(use_scan_matching)
        self.min_cluster_size: int = min_cluster_size

        self.log_odds: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.float32)
        self.state_grid: np.ndarray = np.full(
            (self.rows, self.cols), CELL_UNKNOWN, dtype=np.uint8
        )
        self.frontier_points: list[Point2D] = []
        self._unreachable_cells: list[tuple[int, int]] = []
        self._unreachable_timestamps: dict[tuple[int, int], float] = {}
        self.visited_goals: list[tuple[int, int]] = self._unreachable_cells

    @property
    def coverage_pct(self) -> float:
        """Percentage of grid cells that are known (FREE or OCCUPIED)."""
        total = self.rows * self.cols
        if total == 0:
            return 0.0
        known = int(np.count_nonzero(self.state_grid != CELL_UNKNOWN))
        return 100.0 * known / total

    @property
    def frontier_count(self) -> int:
        """Number of currently cached frontier cluster centroids."""
        return len(self.frontier_points)

    def _world_to_cell_clamped(self, x: float, y: float) -> tuple[int, int]:
        col = min(self.cols - 1, max(0, int(math.floor(x / self.resolution))))
        row = min(self.rows - 1, max(0, int(math.floor(y / self.resolution))))
        return (row, col)

    def _cell_to_world(self, row: int, col: int) -> Point2D:
        return Point2D(
            (col + 0.5) * self.resolution,
            (row + 0.5) * self.resolution,
        )

    def _build_global_grid(self, occ_mask: np.ndarray, inflation_radius: float) -> GlobalOccupancyGrid:
        grid = object.__new__(GlobalOccupancyGrid)
        grid.width = self.width
        grid.height = self.height
        grid.resolution = self.resolution
        grid.inflation_radius = float(inflation_radius)
        grid.cols = self.cols
        grid.rows = self.rows
        raw = occ_mask.astype(np.uint8)
        grid.raw_grid = raw
        grid.grid = (
            _circular_dilate(occ_mask, inflation_radius, self.resolution).astype(np.uint8)
            if inflation_radius > 0.0
            else raw.copy()
        )
        return grid

    def _scan_match(
        self,
        x: float,
        y: float,
        theta: float,
        scan: LidarScan,
    ) -> tuple[float, float, float]:
        """Correlative 2D scan match maximizing hit overlap with existing OCCUPIED cells."""
        hits_mask = np.asarray(scan.hits, dtype=bool)
        if not np.any(hits_mask):
            return (x, y, theta)

        occ_bool = self.state_grid == CELL_OCCUPIED
        if int(np.count_nonzero(occ_bool)) <= _SCAN_MATCH_MIN_OCCUPIED:
            return (x, y, theta)

        hit_ranges = np.asarray(scan.ranges, dtype=np.float64)[hits_mask]
        hit_rel_angles = np.asarray(scan.relative_angles, dtype=np.float64)[hits_mask]
        inv_res = 1.0 / self.resolution
        rows = self.rows
        cols = self.cols

        def _score(px: float, py: float, pt: float) -> int:
            angles = pt + hit_rel_angles
            ex = px + hit_ranges * np.cos(angles)
            ey = py + hit_ranges * np.sin(angles)
            cs = np.floor(ex * inv_res).astype(np.intp)
            rs = np.floor(ey * inv_res).astype(np.intp)
            valid = (rs >= 0) & (rs < rows) & (cs >= 0) & (cs < cols)
            if not np.any(valid):
                return 0
            return int(np.count_nonzero(occ_bool[rs[valid], cs[valid]]))

        base_score = _score(x, y, theta)
        best_score = base_score
        best_pose = (x, y, theta)

        for dt in _SCAN_MATCH_DTHETA:
            cand_t = theta + dt
            angles = cand_t + hit_rel_angles
            rx = hit_ranges * np.cos(angles)
            ry = hit_ranges * np.sin(angles)
            for dx in _SCAN_MATCH_DXY:
                ex = x + dx + rx
                cs = np.floor(ex * inv_res).astype(np.intp)
                c_valid = (cs >= 0) & (cs < cols)
                if not np.any(c_valid):
                    continue
                for dy in _SCAN_MATCH_DXY:
                    if dx == 0.0 and dy == 0.0 and dt == 0.0:
                        continue
                    ey = y + dy + ry
                    rs = np.floor(ey * inv_res).astype(np.intp)
                    valid = c_valid & (rs >= 0) & (rs < rows)
                    if not np.any(valid):
                        continue
                    score = int(np.count_nonzero(occ_bool[rs[valid], cs[valid]]))
                    if score > best_score:
                        best_score = score
                        best_pose = (x + dx, y + dy, cand_t)

        return best_pose

    def update(
        self,
        x: float,
        y: float,
        theta: float,
        scan: LidarScan,
    ) -> tuple[float, float, float]:
        """Integrate a LiDAR scan into the log-odds map and return the estimated pose."""
        est_x = float(x)
        est_y = float(y)
        est_theta = float(theta)

        matched = False
        if self.use_scan_matching:
            nx, ny, nt = self._scan_match(est_x, est_y, est_theta, scan)
            if (nx, ny, nt) != (est_x, est_y, est_theta):
                est_x, est_y, est_theta = nx, ny, nt
                matched = True

        ox_cell, oy_cell = self._world_to_cell_clamped(est_x, est_y)
        # Note: _world_to_cell_clamped returns (row, col)
        r0, c0 = ox_cell, oy_cell

        hits = np.asarray(scan.hits, dtype=bool)
        if matched:
            ranges = np.asarray(scan.ranges, dtype=np.float64)
            angles = est_theta + np.asarray(scan.relative_angles, dtype=np.float64)
            end_x = est_x + ranges * np.cos(angles)
            end_y = est_y + ranges * np.sin(angles)
        else:
            endpoints = np.asarray(scan.endpoints, dtype=np.float64)
            if endpoints.size == 0:
                return (est_x, est_y, est_theta)
            end_x = endpoints[:, 0]
            end_y = endpoints[:, 1]

        min_r = r0
        max_r = r0
        min_c = c0
        max_c = c0
        log_odds = self.log_odds
        l_free = np.float32(LOG_ODDS_FREE)
        l_occ = np.float32(LOG_ODDS_OCC)
        l_min = np.float32(LOG_ODDS_MIN)
        l_max = np.float32(LOG_ODDS_MAX)
        rows = self.rows
        cols = self.cols
        inv_res = 1.0 / self.resolution

        for i in range(end_x.shape[0]):
            r1 = min(rows - 1, max(0, int(math.floor(float(end_y[i]) * inv_res))))
            c1 = min(cols - 1, max(0, int(math.floor(float(end_x[i]) * inv_res))))
            if r1 < min_r:
                min_r = r1
            if r1 > max_r:
                max_r = r1
            if c1 < min_c:
                min_c = c1
            if c1 > max_c:
                max_c = c1

            ray = _bresenham(r0, c0, r1, c1)
            is_hit = bool(hits[i])
            free_end = len(ray) - 1 if is_hit else len(ray)
            for idx in range(free_end):
                rr, cc = ray[idx]
                log_odds[rr, cc] += l_free
            if is_hit:
                hr, hc = ray[-1]
                log_odds[hr, hc] += l_occ

        r_slice = slice(min_r, max_r + 1)
        c_slice = slice(min_c, max_c + 1)
        sub_lo = log_odds[r_slice, c_slice]
        np.clip(sub_lo, l_min, l_max, out=sub_lo)

        sub_state = self.state_grid[r_slice, c_slice]
        sub_state.fill(CELL_UNKNOWN)
        sub_state[sub_lo < THRESH_FREE] = CELL_FREE
        sub_state[sub_lo > THRESH_OCCUPIED] = CELL_OCCUPIED

        return (est_x, est_y, est_theta)

    def detect_frontiers(self) -> list[list[tuple[int, int]]]:
        """Detect 8-connected frontier cell clusters and cache world-frame centroids."""
        sg = self.state_grid
        is_free = sg == CELL_FREE
        is_unk = sg == CELL_UNKNOWN

        adj_unk = np.zeros_like(is_free)
        if self.rows > 1:
            adj_unk[1:, :] |= is_unk[:-1, :]
            adj_unk[:-1, :] |= is_unk[1:, :]
        if self.cols > 1:
            adj_unk[:, 1:] |= is_unk[:, :-1]
            adj_unk[:, :-1] |= is_unk[:, 1:]

        frontier_mask = is_free & adj_unk
        visited = np.zeros_like(frontier_mask)
        clusters: list[list[tuple[int, int]]] = []
        centroids: list[Point2D] = []

        rows, cols = self.rows, self.cols
        fr, fc = np.nonzero(frontier_mask)
        for start_r, start_c in zip(fr.tolist(), fc.tolist(), strict=False):
            if visited[start_r, start_c]:
                continue
            visited[start_r, start_c] = True
            queue: deque[tuple[int, int]] = deque([(start_r, start_c)])
            cluster: list[tuple[int, int]] = []
            while queue:
                cr, cc = queue.popleft()
                cluster.append((cr, cc))
                r_lo = max(0, cr - 1)
                r_hi = min(rows, cr + 2)
                c_lo = max(0, cc - 1)
                c_hi = min(cols, cc + 2)
                for nr in range(r_lo, r_hi):
                    for nc in range(c_lo, c_hi):
                        if frontier_mask[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            queue.append((nr, nc))

            if len(cluster) >= self.min_cluster_size:
                clusters.append(cluster)
                mean_r = sum(p[0] for p in cluster) / len(cluster)
                mean_c = sum(p[1] for p in cluster) / len(cluster)
                centroids.append(
                    Point2D(
                        (mean_c + 0.5) * self.resolution,
                        (mean_r + 0.5) * self.resolution,
                    )
                )

        self.frontier_points = centroids
        return clusters

    def _prune_expired_unreachable(self, now_sec: float | None) -> None:
        if now_sec is None or not self._unreachable_timestamps:
            return
        expired = [
            cell
            for cell, ts in self._unreachable_timestamps.items()
            if (now_sec - ts) >= _UNREACHABLE_TTL_SEC
        ]
        for cell in expired:
            self._unreachable_timestamps.pop(cell, None)
            if cell in self._unreachable_cells:
                self._unreachable_cells.remove(cell)

    def _is_near_unreachable(self, pt: Point2D) -> bool:
        for ur, uc in self._unreachable_cells:
            upt = self._cell_to_world(ur, uc)
            if pt.distance_to(upt) <= _UNREACHABLE_SKIP_RADIUS_M:
                return True
        return False

    def clear_unreachable(self) -> None:
        """Clear temporarily blacklisted frontier cells for a fresh retry pass."""
        self._unreachable_cells.clear()
        self._unreachable_timestamps.clear()

    def build_planning_grid(
        self,
        inflation_radius: float = EXPLORE_INFLATION_M,
    ) -> GlobalOccupancyGrid:
        """Build a planning grid inflating OCCUPIED cells and blocking UNKNOWN cells."""
        _require_non_negative_finite(inflation_radius, "inflation_radius")
        occ_mask = self.state_grid == CELL_OCCUPIED
        inflated_occ = (
            _circular_dilate(occ_mask, inflation_radius, self.resolution)
            if inflation_radius > 0.0
            else occ_mask.copy()
        )
        blocked = inflated_occ | (self.state_grid == CELL_UNKNOWN)
        grid = object.__new__(GlobalOccupancyGrid)
        grid.width = self.width
        grid.height = self.height
        grid.resolution = self.resolution
        grid.inflation_radius = float(inflation_radius)
        grid.cols = self.cols
        grid.rows = self.rows
        grid.raw_grid = (self.state_grid != CELL_FREE).astype(np.uint8)
        grid.grid = blocked.astype(np.uint8)
        return grid

    def plan_goal_and_path(
        self,
        x: float,
        y: float,
        *,
        now_sec: float | None = None,
    ) -> tuple[Point2D | None, PlanResult | None, list[Point2D]]:
        """Choose the best reachable frontier (favoring large + close) and return its A* plan."""
        self._prune_expired_unreachable(now_sec)
        clusters = self.detect_frontiers()
        if not clusters:
            return (None, None, self.frontier_points)

        start = Point2D(float(x), float(y))
        candidates: list[tuple[float, Point2D, list[tuple[int, int]]]] = []
        for cluster, centroid in zip(clusters, self.frontier_points, strict=False):
            if self._is_near_unreachable(centroid):
                continue
            dist = start.distance_to(centroid)
            size_bonus = 1.0 + 0.15 * min(len(cluster), 40)
            candidates.append((dist / size_bonus, centroid, cluster))

        candidates.sort(key=lambda item: item[0])

        for inflation in (EXPLORE_INFLATION_M, INFLATION_RADIUS):
            temp_grid = self.build_planning_grid(inflation_radius=inflation)
            for _, centroid, cluster in candidates:
                res = plan_astar(temp_grid, start, centroid, snap_goal_to_free=False)
                if res.success and res.path:
                    return (centroid, res, self.frontier_points)

                # Fallback: try up to 5 closest unblocked cells in the cluster.
                free_cells: list[tuple[float, Point2D]] = []
                for rc in cluster:
                    if temp_grid.grid[rc[0], rc[1]] != CELL_FREE:
                        continue
                    pt = self._cell_to_world(rc[0], rc[1])
                    if self._is_near_unreachable(pt):
                        continue
                    free_cells.append((pt.distance_to(centroid), pt))
                free_cells.sort(key=lambda item: item[0])
                for _, fallback_pt in free_cells[:5]:
                    res_fb = plan_astar(temp_grid, start, fallback_pt, snap_goal_to_free=False)
                    if res_fb.success and res_fb.path:
                        return (fallback_pt, res_fb, self.frontier_points)
            if inflation == INFLATION_RADIUS:
                break

        return (None, None, self.frontier_points)

    def next_frontier_goal(self, x: float, y: float) -> tuple[Point2D | None, list[Point2D]]:
        """Choose the nearest reachable frontier centroid using A* on current SLAM obstacles."""
        goal, _, frontiers = self.plan_goal_and_path(x, y)
        return (goal, frontiers)

    def mark_unreachable(self, goal: Point2D, *, now_sec: float | None = None) -> None:
        """Record a frontier goal cell as temporarily unreachable so the explorer skips it."""
        cell = self._world_to_cell_clamped(goal.x, goal.y)
        if cell not in self._unreachable_cells:
            self._unreachable_cells.append(cell)
        if now_sec is not None:
            self._unreachable_timestamps[cell] = float(now_sec)

    def export_global_grid(self, inflation_radius: float = INFLATION_RADIUS) -> GlobalOccupancyGrid:
        """Export an inflated GlobalOccupancyGrid treating UNKNOWN cells as OCCUPIED."""
        _require_non_negative_finite(inflation_radius, "inflation_radius")
        occ_or_unknown = self.state_grid != CELL_FREE
        return self._build_global_grid(occ_or_unknown, inflation_radius)

    def compute_map_quality(
        self,
        ground_truth_grid: GlobalOccupancyGrid,
        elapsed_sec: float = 0.0,
        stop_reason: str = "",
    ) -> SlamMetrics:
        """Compute coverage, precision, recall, and IoU against uninflated ground truth."""
        raw_gt = getattr(ground_truth_grid, "raw_grid", None)
        gt_source = raw_gt if raw_gt is not None else ground_truth_grid.grid
        gt_occ = gt_source == CELL_OCCUPIED
        slam_occ = self.state_grid == CELL_OCCUPIED

        if gt_occ.shape != slam_occ.shape:
            raise ValueError(
                f"Grid shape mismatch: SLAM {slam_occ.shape} vs ground truth {gt_occ.shape}"
            )

        tp = int(np.count_nonzero(slam_occ & gt_occ))
        fp = int(np.count_nonzero(slam_occ & ~gt_occ))
        fn = int(np.count_nonzero(~slam_occ & gt_occ))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

        return SlamMetrics(
            coverage_pct=self.coverage_pct,
            precision=float(precision),
            recall=float(recall),
            iou=float(iou),
            elapsed_sec=float(elapsed_sec),
            stop_reason=stop_reason,
        )
