"""Global static and local dynamic 2D occupancy grids for planning and perception."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from core.models import (
    DEFAULT_RESOLUTION,
    INFLATION_RADIUS,
    LOCAL_GRID_SIZE_METERS,
    Point2D,
    RestaurantMap,
    _require_non_negative_finite,
    _require_positive_finite,
)

CELL_FREE: int = 0
CELL_OCCUPIED: int = 1


def _rasterize_map(
    rmap: RestaurantMap,
    rows: int,
    cols: int,
    inflation_radius: float,
) -> np.ndarray:
    """Rasterize walls, tables, and chairs inflated by inflation_radius into uint8 grid."""
    res = rmap.resolution
    occupied = np.zeros((rows, cols), dtype=bool)

    xs = (np.arange(cols, dtype=np.float64) + 0.5) * res
    ys = (np.arange(rows, dtype=np.float64) + 0.5) * res

    def _fill_box(bounds: tuple[float, float, float, float]) -> None:
        ix0 = bounds[0] - inflation_radius
        iy0 = bounds[1] - inflation_radius
        ix1 = bounds[2] + inflation_radius
        iy1 = bounds[3] + inflation_radius
        c0 = max(0, int(math.floor(ix0 / res)) - 1)
        c1 = min(cols, int(math.ceil(ix1 / res)) + 1)
        r0 = max(0, int(math.floor(iy0 / res)) - 1)
        r1 = min(rows, int(math.ceil(iy1 / res)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        c_mask = (xs[c0:c1] >= ix0) & (xs[c0:c1] <= ix1)
        r_mask = (ys[r0:r1] >= iy0) & (ys[r0:r1] <= iy1)
        occupied[r0:r1, c0:c1] |= r_mask[:, None] & c_mask[None, :]

    def _fill_circle(cx: float, cy: float, radius: float) -> None:
        eff_r = radius + inflation_radius
        ix0, iy0 = cx - eff_r, cy - eff_r
        ix1, iy1 = cx + eff_r, cy + eff_r
        c0 = max(0, int(math.floor(ix0 / res)) - 1)
        c1 = min(cols, int(math.ceil(ix1 / res)) + 1)
        r0 = max(0, int(math.floor(iy0 / res)) - 1)
        r1 = min(rows, int(math.ceil(iy1 / res)) + 1)
        if c0 >= c1 or r0 >= r1:
            return
        dx = xs[c0:c1][None, :] - cx
        dy = ys[r0:r1][:, None] - cy
        occupied[r0:r1, c0:c1] |= (dx * dx + dy * dy) <= (eff_r * eff_r)

    for wall in rmap.walls:
        _fill_box(wall.bounds)
    for table in rmap.tables:
        _fill_box(table.bounds)
        for chair in table.chairs:
            _fill_circle(chair.x, chair.y, chair.r)

    return occupied.astype(np.uint8)


class GlobalOccupancyGrid:
    """Static global 2D occupancy grid built from a RestaurantMap."""

    def __init__(
        self,
        rmap: RestaurantMap,
        inflation_radius: float = INFLATION_RADIUS,
    ) -> None:
        _require_non_negative_finite(inflation_radius, "inflation_radius")
        self.width: float = rmap.width
        self.height: float = rmap.height
        self.resolution: float = rmap.resolution
        self.inflation_radius: float = float(inflation_radius)
        self.cols: int = max(1, int(round(rmap.width / rmap.resolution)))
        self.rows: int = max(1, int(round(rmap.height / rmap.resolution)))
        self.raw_grid: np.ndarray = _rasterize_map(rmap, self.rows, self.cols, 0.0)
        self.grid: np.ndarray = (
            self.raw_grid.copy()
            if self.inflation_radius == 0.0
            else _rasterize_map(rmap, self.rows, self.cols, self.inflation_radius)
        )

    def world_to_grid(self, x: float, y: float) -> tuple[int, int] | None:
        """Map world (x, y) to (row, col), or None if outside [0, width] x [0, height]."""
        if not (0.0 <= x <= self.width and 0.0 <= y <= self.height):
            return None
        col = min(self.cols - 1, max(0, int(math.floor(x / self.resolution))))
        row = min(self.rows - 1, max(0, int(math.floor(y / self.resolution))))
        return (row, col)

    def grid_to_world(self, row: int, col: int) -> Point2D:
        """Return the world-frame center of cell (row, col)."""
        if not self.in_bounds(row, col):
            raise IndexError(
                f"Grid cell ({row}, {col}) out of bounds for shape ({self.rows}, {self.cols})"
            )
        return Point2D(
            (col + 0.5) * self.resolution,
            (row + 0.5) * self.resolution,
        )

    def in_bounds(self, row: int, col: int) -> bool:
        """Return True if (row, col) lies within the grid dimensions."""
        return 0 <= row < self.rows and 0 <= col < self.cols

    def is_occupied(self, row: int, col: int) -> bool:
        """Return True if (row, col) is out of bounds or occupied."""
        if not self.in_bounds(row, col):
            return True
        return bool(self.grid[row, col] == CELL_OCCUPIED)

    def is_free(self, row: int, col: int) -> bool:
        """Return True if (row, col) is in bounds and free."""
        return not self.is_occupied(row, col)

    def is_world_point_free(self, x: float, y: float) -> bool:
        """Return True if world point (x, y) is inside the map and its cell is free."""
        cell = self.world_to_grid(x, y)
        if cell is None:
            return False
        return self.is_free(cell[0], cell[1])

    def occupied_bool_mask(self) -> np.ndarray:
        """Return a boolean copy/view of occupied cells (True where occupied)."""
        return self.grid.astype(bool)

    def with_extra_circles(
        self,
        circles: Sequence[tuple[float, float, float]],
    ) -> GlobalOccupancyGrid:
        """Return a shallow clone with extra circular obstacles rasterized onto grid."""
        clone = object.__new__(GlobalOccupancyGrid)
        clone.width = self.width
        clone.height = self.height
        clone.resolution = self.resolution
        clone.inflation_radius = self.inflation_radius
        clone.cols = self.cols
        clone.rows = self.rows
        clone.raw_grid = self.raw_grid
        clone.grid = self.grid.copy()

        if not circles:
            return clone

        res = self.resolution
        xs = (np.arange(self.cols, dtype=np.float64) + 0.5) * res
        ys = (np.arange(self.rows, dtype=np.float64) + 0.5) * res
        for cx, cy, eff_r in circles:
            if eff_r <= 0.0:
                continue
            c0 = max(0, int(math.floor((cx - eff_r) / res)) - 1)
            c1 = min(self.cols, int(math.ceil((cx + eff_r) / res)) + 1)
            r0 = max(0, int(math.floor((cy - eff_r) / res)) - 1)
            r1 = min(self.rows, int(math.ceil((cy + eff_r) / res)) + 1)
            if c0 >= c1 or r0 >= r1:
                continue
            dx = xs[c0:c1][None, :] - cx
            dy = ys[r0:r1][:, None] - cy
            mask = (dx * dx + dy * dy) <= (eff_r * eff_r)
            clone.grid[r0:r1, c0:c1][mask] = CELL_OCCUPIED
        return clone

    def free_space_ratio(self) -> float:
        """Return the fraction of grid cells that are free in the inflated grid."""
        return float(np.mean(self.grid == CELL_FREE))

    def find_nearest_free_cell(
        self,
        x: float,
        y: float,
        max_search_radius_m: float | None = None,
    ) -> tuple[int, int] | None:
        """Find the Euclidean-nearest free cell to world point (x, y).

        If (x, y) lies outside the map bounds, it is clamped to the nearest valid cell.
        Returns None if no free cell is found within max_search_radius_m (or on the grid).
        """
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"Coordinates must be finite, got x={x!r}, y={y!r}")
        if max_search_radius_m is not None:
            _require_non_negative_finite(max_search_radius_m, "max_search_radius_m")

        cell = self.world_to_grid(x, y)
        if cell is not None:
            start_row, start_col = cell
        else:
            start_col = min(self.cols - 1, max(0, int(math.floor(x / self.resolution))))
            start_row = min(self.rows - 1, max(0, int(math.floor(y / self.resolution))))

        if self.is_free(start_row, start_col):
            if max_search_radius_m is None:
                return (start_row, start_col)
            center = self.grid_to_world(start_row, start_col)
            if math.hypot(center.x - x, center.y - y) <= max_search_radius_m:
                return (start_row, start_col)
            return None

        best_cell: tuple[int, int] | None = None
        d_best = float("inf")
        max_grid_ring = max(self.rows, self.cols)
        if max_search_radius_m is not None:
            max_grid_ring = min(
                max_grid_ring,
                int(math.ceil(max_search_radius_m / self.resolution)) + 2,
            )

        res = self.resolution
        for k in range(1, max_grid_ring + 1):
            r_min = start_row - k
            r_max = start_row + k
            c_min = start_col - k
            c_max = start_col + k

            for r in (r_min, r_max):
                if 0 <= r < self.rows:
                    cy = (r + 0.5) * res
                    for c in range(max(0, c_min), min(self.cols, c_max + 1)):
                        if self.grid[r, c] == CELL_FREE:
                            d = math.hypot((c + 0.5) * res - x, cy - y)
                            if (max_search_radius_m is None or d <= max_search_radius_m) and d < d_best:
                                d_best = d
                                best_cell = (r, c)

            for c in (c_min, c_max):
                if 0 <= c < self.cols:
                    cx = (c + 0.5) * res
                    for r in range(max(0, r_min + 1), min(self.rows, r_max)):
                        if self.grid[r, c] == CELL_FREE:
                            d = math.hypot(cx - x, (r + 0.5) * res - y)
                            if (max_search_radius_m is None or d <= max_search_radius_m) and d < d_best:
                                d_best = d
                                best_cell = (r, c)

            if best_cell is not None and k > math.ceil(d_best / res):
                break

        return best_cell


class LocalOccupancyGrid:
    """World-aligned local occupancy grid centered on the robot."""

    def __init__(
        self,
        size_meters: float = LOCAL_GRID_SIZE_METERS,
        resolution: float = DEFAULT_RESOLUTION,
    ) -> None:
        _require_positive_finite(size_meters, "size_meters")
        _require_positive_finite(resolution, "resolution")
        self.size_meters: float = float(size_meters)
        self.resolution: float = float(resolution)
        self.cells: int = max(1, int(round(self.size_meters / self.resolution)))
        self.rows: int = self.cells
        self.cols: int = self.cells
        self.center_x: float = 0.0
        self.center_y: float = 0.0
        self.grid: np.ndarray = np.zeros((self.rows, self.cols), dtype=np.uint8)

    @property
    def origin_x(self) -> float:
        """Return the minimum X coordinate of the current local window."""
        return self.center_x - self.size_meters / 2.0

    @property
    def origin_y(self) -> float:
        """Return the minimum Y coordinate of the current local window."""
        return self.center_y - self.size_meters / 2.0

    def clear(self) -> None:
        """Reset all cells in the local grid to CELL_FREE."""
        self.grid.fill(CELL_FREE)

    def world_to_local(self, wx: float, wy: float) -> tuple[int, int] | None:
        """Map world (wx, wy) to local (row, col), or None if outside the window."""
        ox = self.origin_x
        oy = self.origin_y
        if not (ox <= wx <= ox + self.size_meters and oy <= wy <= oy + self.size_meters):
            return None
        col = min(self.cols - 1, max(0, int(math.floor((wx - ox) / self.resolution))))
        row = min(self.rows - 1, max(0, int(math.floor((wy - oy) / self.resolution))))
        return (row, col)

    def local_to_world(self, row: int, col: int) -> Point2D:
        """Return the world-frame center of local cell (row, col)."""
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise IndexError(
                f"Local grid cell ({row}, {col}) out of bounds for shape ({self.rows}, {self.cols})"
            )
        return Point2D(
            self.origin_x + (col + 0.5) * self.resolution,
            self.origin_y + (row + 0.5) * self.resolution,
        )

    def update_from_points(
        self,
        robot_x: float,
        robot_y: float,
        hit_points: np.ndarray | Sequence[Point2D],
    ) -> None:
        """Recenter window on (robot_x, robot_y), clear grid, and mark in-window hits."""
        self.center_x = float(robot_x)
        self.center_y = float(robot_y)
        self.clear()

        if isinstance(hit_points, np.ndarray):
            pts = np.asarray(hit_points, dtype=np.float64)
            if pts.size == 0:
                return
            if pts.ndim != 2 or pts.shape[1] != 2:
                raise ValueError(f"hit_points array must have shape (N, 2), got {pts.shape}")
        else:
            if not hit_points:
                return
            pts = np.array([(p.x, p.y) for p in hit_points], dtype=np.float64)

        ox = self.origin_x
        oy = self.origin_y
        wx = pts[:, 0]
        wy = pts[:, 1]
        in_win = (
            (wx >= ox)
            & (wx <= ox + self.size_meters)
            & (wy >= oy)
            & (wy <= oy + self.size_meters)
        )
        if not np.any(in_win):
            return

        cols = np.clip(
            np.floor((wx[in_win] - ox) / self.resolution).astype(np.intp),
            0,
            self.cols - 1,
        )
        rows = np.clip(
            np.floor((wy[in_win] - oy) / self.resolution).astype(np.intp),
            0,
            self.rows - 1,
        )
        self.grid[rows, cols] = CELL_OCCUPIED

    def update_from_scan(self, scan: Any) -> None:
        """Update local occupancy grid from a LiDAR scan with origin_x, origin_y, hit_points."""
        self.update_from_points(scan.origin_x, scan.origin_y, scan.hit_points)
