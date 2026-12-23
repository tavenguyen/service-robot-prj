"""2D 360-degree vectorized LiDAR sensor simulation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.models import (
    LIDAR_MAX_RANGE,
    LIDAR_NOISE_STD,
    LIDAR_NUM_RAYS,
    CircleObstacle,
    Person,
    RestaurantMap,
)


@dataclass(frozen=True, slots=True)
class LidarScan:
    """Result of a single 360-degree 2D LiDAR scan in world coordinates."""

    origin_x: float
    origin_y: float
    origin_theta: float
    relative_angles: np.ndarray
    world_angles: np.ndarray
    ranges: np.ndarray
    true_ranges: np.ndarray
    hits: np.ndarray
    endpoints: np.ndarray
    hit_points: np.ndarray


class Lidar2D:
    """Vectorized 2D LiDAR scanner against static map geometry and dynamic obstacles."""

    def __init__(
        self,
        rmap: RestaurantMap,
        num_rays: int = LIDAR_NUM_RAYS,
        max_range: float = LIDAR_MAX_RANGE,
        noise_std: float = LIDAR_NOISE_STD,
        rng: np.random.Generator | None = None,
    ) -> None:
        if isinstance(num_rays, bool) or not isinstance(num_rays, int) or num_rays < 1:
            raise ValueError(f"num_rays must be an integer >= 1, got {num_rays!r}")
        if not math.isfinite(max_range) or max_range <= 0.0:
            raise ValueError(f"max_range must be finite and > 0, got {max_range!r}")
        if not math.isfinite(noise_std) or noise_std < 0.0:
            raise ValueError(f"noise_std must be finite and >= 0, got {noise_std!r}")

        self.rmap = rmap
        self.num_rays = num_rays
        self.max_range = float(max_range)
        self.noise_std = float(noise_std)
        self.rng = rng if rng is not None else np.random.default_rng()

        self.relative_angles: np.ndarray = np.linspace(
            0.0,
            2.0 * math.pi,
            self.num_rays,
            endpoint=False,
            dtype=np.float64,
        )
        self._static_boxes: np.ndarray = np.empty((0, 4), dtype=np.float64)
        self._static_circles: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.rebuild_static_cache(rmap)

    def rebuild_static_cache(self, rmap: RestaurantMap | None = None) -> None:
        """Rebuild cached AABBs (walls, tables) and circles (chairs) from the map."""
        if rmap is not None:
            self.rmap = rmap

        boxes: list[tuple[float, float, float, float]] = [wall.bounds for wall in self.rmap.walls]
        circles: list[tuple[float, float, float]] = []
        for table in self.rmap.tables:
            boxes.append(table.bounds)
            for chair in table.chairs:
                circles.append((chair.x, chair.y, chair.r))

        self._static_boxes = (
            np.asarray(boxes, dtype=np.float64) if boxes else np.empty((0, 4), dtype=np.float64)
        )
        self._static_circles = (
            np.asarray(circles, dtype=np.float64)
            if circles
            else np.empty((0, 3), dtype=np.float64)
        )

    def scan(
        self,
        x: float,
        y: float,
        theta: float,
        people: Sequence[Person] = (),
        other_robots: Sequence[CircleObstacle | Any] = (),
        *,
        include_seated_people: bool = False,
        add_noise: bool = True,
        precollected_dynamic_circles: np.ndarray | None = None,
    ) -> LidarScan:
        """Cast all LiDAR rays from pose (x, y, theta) and return a LidarScan."""
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(theta)):
            raise ValueError(f"Scan pose must be finite, got ({x!r}, {y!r}, {theta!r})")

        ox = float(x)
        oy = float(y)
        otheta = float(theta)

        world_angles = otheta + self.relative_angles
        dx = np.cos(world_angles)
        dy = np.sin(world_angles)

        r_max = self.max_range
        min_t = np.full(self.num_rays, np.inf, dtype=np.float64)

        if self._static_boxes.shape[0] > 0:
            b = self._static_boxes
            box_mask = (
                (b[:, 2] >= ox - r_max)
                & (b[:, 0] <= ox + r_max)
                & (b[:, 3] >= oy - r_max)
                & (b[:, 1] <= oy + r_max)
            )
            if np.any(box_mask):
                t_boxes = self._raycast_boxes(ox, oy, dx, dy, b[box_mask])
                min_t = np.minimum(min_t, t_boxes)

        static_circles: np.ndarray | None = None
        if self._static_circles.shape[0] > 0:
            sc = self._static_circles
            cdx = sc[:, 0] - ox
            cdy = sc[:, 1] - oy
            limit = r_max + sc[:, 2]
            circ_mask = (cdx * cdx + cdy * cdy) <= (limit * limit)
            if np.any(circ_mask):
                static_circles = sc[circ_mask]

        if precollected_dynamic_circles is not None:
            dyn = np.asarray(precollected_dynamic_circles, dtype=np.float64)
            if dyn.shape[0] > 0:
                ddx = dyn[:, 0] - ox
                ddy = dyn[:, 1] - oy
                dist_sq = ddx * ddx + ddy * ddy
                limit = r_max + dyn[:, 2]
                dyn_mask = (dist_sq > 1e-12) & (dist_sq <= limit * limit)
                dynamic_circles = (
                    dyn[dyn_mask]
                    if np.any(dyn_mask)
                    else np.empty((0, 3), dtype=np.float64)
                )
            else:
                dynamic_circles = np.empty((0, 3), dtype=np.float64)
        else:
            dynamic_circles = self._collect_dynamic_circles(
                ox,
                oy,
                people=people,
                other_robots=other_robots,
                include_seated_people=include_seated_people,
                max_range=r_max,
            )
        if static_circles is not None and dynamic_circles.shape[0] > 0:
            all_circles = np.vstack((static_circles, dynamic_circles))
        elif static_circles is not None:
            all_circles = static_circles
        else:
            all_circles = dynamic_circles

        if all_circles.shape[0] > 0:
            t_circles = self._raycast_circles(ox, oy, dx, dy, all_circles)
            min_t = np.minimum(min_t, t_circles)

        hits = min_t <= self.max_range
        true_ranges = np.minimum(min_t, self.max_range)
        ranges = true_ranges.copy()

        if add_noise and self.noise_std > 0.0 and np.any(hits):
            noise = self.rng.normal(0.0, self.noise_std, size=int(np.count_nonzero(hits)))
            ranges[hits] = np.clip(ranges[hits] + noise, 0.0, self.max_range)

        endpoints = np.empty((self.num_rays, 2), dtype=np.float64)
        endpoints[:, 0] = ox + ranges * dx
        endpoints[:, 1] = oy + ranges * dy
        hit_points = endpoints[hits]

        return LidarScan(
            origin_x=ox,
            origin_y=oy,
            origin_theta=otheta,
            relative_angles=self.relative_angles.copy(),
            world_angles=world_angles,
            ranges=ranges,
            true_ranges=true_ranges,
            hits=hits,
            endpoints=endpoints,
            hit_points=hit_points,
        )

    @staticmethod
    def _slab_bounds(
        origin: float,
        direction: np.ndarray,
        bmin: np.ndarray,
        bmax: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute ray-slab entry and exit t values along one axis without zero division."""
        nonzero = direction != 0.0
        inv_dir = np.zeros_like(direction)
        inv_dir[nonzero] = 1.0 / direction[nonzero]
        inv_col = inv_dir[:, None]

        t1 = (bmin[None, :] - origin) * inv_col
        t2 = (bmax[None, :] - origin) * inv_col
        inside = (bmin <= origin) & (origin <= bmax)

        t_min = np.where(
            nonzero[:, None],
            np.minimum(t1, t2),
            np.where(inside[None, :], -np.inf, np.inf),
        )
        t_max = np.where(
            nonzero[:, None],
            np.maximum(t1, t2),
            np.where(inside[None, :], np.inf, -np.inf),
        )
        return t_min, t_max

    @classmethod
    def _raycast_boxes(
        cls,
        ox: float,
        oy: float,
        dx: np.ndarray,
        dy: np.ndarray,
        boxes: np.ndarray,
    ) -> np.ndarray:
        """Compute closest non-negative hit distance per ray against (M, 4) AABBs."""
        if boxes.shape[0] == 0:
            return np.full(dx.shape[0], np.inf, dtype=np.float64)
        tx_min, tx_max = cls._slab_bounds(ox, dx, boxes[:, 0], boxes[:, 2])
        ty_min, ty_max = cls._slab_bounds(oy, dy, boxes[:, 1], boxes[:, 3])

        t_enter = np.maximum(tx_min, ty_min)
        t_exit = np.minimum(tx_max, ty_max)
        hit_mask = (t_exit >= 0.0) & (t_enter <= t_exit)
        t_box = np.where(hit_mask, np.maximum(t_enter, 0.0), np.inf)
        return np.min(t_box, axis=1)

    @staticmethod
    def _raycast_circles(
        ox: float,
        oy: float,
        dx: np.ndarray,
        dy: np.ndarray,
        circles: np.ndarray,
    ) -> np.ndarray:
        """Compute closest non-negative hit distance per ray against (C, 3) circles."""
        oc_x = circles[:, 0] - ox
        oc_y = circles[:, 1] - oy
        r = circles[:, 2]

        b = dx[:, None] * oc_x[None, :] + dy[:, None] * oc_y[None, :]
        c = oc_x * oc_x + oc_y * oc_y - r * r
        disc = b * b - c[None, :]

        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t1 = b - sqrt_disc
        t2 = b + sqrt_disc

        hit_mask = (disc >= 0.0) & (t2 >= 0.0)
        t_circle = np.where(hit_mask, np.maximum(t1, 0.0), np.inf)
        return np.min(t_circle, axis=1)

    @staticmethod
    def _collect_dynamic_circles(
        ox: float,
        oy: float,
        *,
        people: Sequence[Person],
        other_robots: Sequence[CircleObstacle | Any],
        include_seated_people: bool,
        max_range: float = math.inf,
    ) -> np.ndarray:
        """Collect (x, y, radius) circles for active dynamic people and other robots."""
        circles: list[tuple[float, float, float]] = []

        for person in people:
            if include_seated_people:
                if not person.is_active:
                    continue
            elif not person.is_dynamic_obstacle:
                continue
            px = person.x
            py = person.y
            pr = person.radius
            pdx = px - ox
            pdy = py - oy
            limit = max_range + pr
            if pdx * pdx + pdy * pdy <= limit * limit:
                circles.append((px, py, pr))

        for robot in other_robots:
            rx = float(robot.x)
            ry = float(robot.y)
            rdx = rx - ox
            rdy = ry - oy
            dist_sq = rdx * rdx + rdy * rdy
            if dist_sq <= 1e-12:
                continue
            radius = getattr(robot, "radius", None)
            if radius is None:
                radius = robot.r
            rr = float(radius)
            limit = max_range + rr
            if dist_sq <= limit * limit:
                circles.append((rx, ry, rr))

        return (
            np.asarray(circles, dtype=np.float64)
            if circles
            else np.empty((0, 3), dtype=np.float64)
        )
