"""Real-time PyQt5 simulation canvas widget for restaurant_robot_sim."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PyQt5.QtWidgets import QWidget

from core.models import (
    DEFAULT_MAP_HEIGHT,
    DEFAULT_MAP_WIDTH,
    SAFETY_BRAKE_DISTANCE,
    DishStatus,
    Person,
    PersonState,
    PlannerType,
    RestaurantMap,
    Table,
)
from core.occupancy_grid import CELL_OCCUPIED
from core.omni_robot import OmniRobot
from core.task_scheduler import TaskScheduler
from ui.coord_transform import CoordinateTransform


@dataclass(slots=True)
class DebugLayerConfig:
    """Visibility toggles for the 6 simulation debug layers."""

    global_grid: bool = False
    local_grid: bool = False
    planned_path: bool = True
    lidar: bool = False
    dwa_trajectories: bool = False
    body_frame: bool = True


def _grid_to_argb_image(grid: np.ndarray, argb_occupied: int) -> QImage | None:
    """Convert a 2D uint8 occupancy grid (row 0 = world +Y bottom) to a flipped ARGB32 QImage."""
    if grid.ndim != 2 or grid.size == 0:
        return None
    rows, cols = grid.shape
    flipped = np.ascontiguousarray(grid[::-1, :])
    argb = np.zeros((rows, cols), dtype=np.uint32)
    argb[flipped == CELL_OCCUPIED] = np.uint32(argb_occupied)
    img = QImage(
        argb.data,
        cols,
        rows,
        cols * 4,
        QImage.Format_ARGB32,
    )
    return img.copy()


def _draw_arrow(
    painter: QPainter,
    start: QPointF,
    tip: QPointF,
    color: QColor,
    width: float = 2.0,
    head_len: float = 6.0,
) -> None:
    """Draw a line segment with an arrowhead at tip in screen coordinates."""
    painter.setPen(QPen(color, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.drawLine(start, tip)
    dx = tip.x() - start.x()
    dy = tip.y() - start.y()
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return
    ux = dx / length
    uy = dy / length
    px = -uy
    py = ux
    wing1 = QPointF(tip.x() - head_len * ux + (head_len * 0.55) * px,
                    tip.y() - head_len * uy + (head_len * 0.55) * py)
    wing2 = QPointF(tip.x() - head_len * ux - (head_len * 0.55) * px,
                    tip.y() - head_len * uy - (head_len * 0.55) * py)
    painter.drawLine(tip, wing1)
    painter.drawLine(tip, wing2)


class SimCanvas(QWidget):
    """Interactive 2D real-time simulation canvas in the Robotics World Frame."""

    MIN_SCALE: float = 15.0
    MAX_SCALE: float = 80.0
    DEFAULT_SCALE: float = 50.0

    table_clicked = pyqtSignal(int)
    robot_clicked = pyqtSignal(str)
    cursor_world_moved = pyqtSignal(float, float)

    def __init__(
        self,
        scheduler: TaskScheduler | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self._scheduler: TaskScheduler | None = scheduler
        self._active_robot_id: str | None = None
        self._debug: DebugLayerConfig = DebugLayerConfig()

        map_w = scheduler.rmap.width if scheduler is not None else DEFAULT_MAP_WIDTH
        map_h = scheduler.rmap.height if scheduler is not None else DEFAULT_MAP_HEIGHT
        self._transform = CoordinateTransform(
            map_width=map_w,
            map_height=map_h,
            scale=self.DEFAULT_SCALE,
        )
        self._global_grid_image: QImage | None = self._build_global_grid_image()
        self._static_cache: QPixmap | None = None
        self._static_cache_key: tuple[int, int, bool, int, float] | None = None
        self._update_canvas_size()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def transform(self) -> CoordinateTransform:
        """Return the current world-to-screen CoordinateTransform."""
        return self._transform

    @property
    def debug_layers(self) -> DebugLayerConfig:
        """Return the current DebugLayerConfig."""
        return self._debug

    def set_scheduler(self, scheduler: TaskScheduler) -> None:
        """Attach a new TaskScheduler, rebuild transform & cached grid image, and repaint."""
        self._scheduler = scheduler
        self._transform = CoordinateTransform(
            map_width=scheduler.rmap.width,
            map_height=scheduler.rmap.height,
            scale=self._transform.scale,
        )
        self._global_grid_image = self._build_global_grid_image()
        self._static_cache = None
        self._static_cache_key = None
        self._update_canvas_size()
        self.update()

    def set_active_robot_id(self, robot_id: str | None) -> None:
        """Highlight robot_id as the currently selected/controlled robot."""
        if robot_id == self._active_robot_id:
            return
        self._active_robot_id = robot_id
        self.update()

    def set_debug_layers(self, config: DebugLayerConfig) -> None:
        """Update debug overlay visibility configuration and repaint."""
        self._debug = config
        self.update()

    def set_scale(self, scale: float) -> None:
        """Set display scale in px/m, clamped to [MIN_SCALE, MAX_SCALE]."""
        clamped = max(self.MIN_SCALE, min(self.MAX_SCALE, float(scale)))
        if math.isclose(clamped, self._transform.scale, abs_tol=1e-6):
            return
        map_w = self._scheduler.rmap.width if self._scheduler is not None else DEFAULT_MAP_WIDTH
        map_h = self._scheduler.rmap.height if self._scheduler is not None else DEFAULT_MAP_HEIGHT
        self._transform = CoordinateTransform(
            map_width=map_w,
            map_height=map_h,
            scale=clamped,
        )
        self._update_canvas_size()
        self.update()

    def zoom_in(self) -> None:
        """Increase canvas zoom by 5 px/m."""
        self.set_scale(self._transform.scale + 5.0)

    def zoom_out(self) -> None:
        """Decrease canvas zoom by 5 px/m."""
        self.set_scale(self._transform.scale - 5.0)

    def reset_zoom(self) -> None:
        """Reset canvas zoom to DEFAULT_SCALE."""
        self.set_scale(self.DEFAULT_SCALE)

    def fit_to_viewport(self, viewport_w: int, viewport_h: int, padding: int = 8) -> float:
        """Compute and apply the largest scale that fits the whole map inside viewport."""
        avail_w = max(1.0, float(viewport_w - padding) - 2.0 * self._transform.margin_x)
        avail_h = max(1.0, float(viewport_h - padding) - 2.0 * self._transform.margin_y)
        map_w = max(1e-3, self._transform.map_width)
        map_h = max(1e-3, self._transform.map_height)
        target = min(avail_w / map_w, avail_h / map_h, self.DEFAULT_SCALE)
        self.set_scale(target)
        return self._transform.scale

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_canvas_size(self) -> None:
        w_px, h_px = self._transform.canvas_size()
        self.setFixedSize(w_px, h_px)

    def _build_global_grid_image(self) -> QImage | None:
        if self._scheduler is None:
            return None
        # Semi-transparent dark slate/blue-gray: ARGB = (115, 55, 71, 79)
        argb_occ = (115 << 24) | (55 << 16) | (71 << 8) | 79
        return _grid_to_argb_image(self._scheduler.global_grid.grid, argb_occ)

    def _active_robot(self) -> OmniRobot | None:
        if self._scheduler is None or self._active_robot_id is None:
            return None
        return self._scheduler.get_robot(self._active_robot_id)

    def _table_active_dish_count(self, table_id: int) -> int:
        if self._scheduler is None:
            return 0
        return sum(
            1
            for order in self._scheduler.orders
            if order.table_id == table_id and order.status != DishStatus.DELIVERED
        )

    def _table_status_colors(
        self,
        table: Table,
        active_counts: dict[int, int] | None = None,
    ) -> tuple[QColor, QColor]:
        """Return (fill_color, border_color) based on customer & order state."""
        if self._scheduler is not None:
            group_id = self._scheduler.customer_flow.table_to_group.get(table.id)
            group = (
                self._scheduler.customer_flow.groups.get(group_id)
                if group_id is not None
                else None
            )
            if group is not None and group.is_eating:
                return QColor("#C8E6C9"), QColor("#2E7D32")
            active_dishes = (
                active_counts.get(table.id, 0)
                if active_counts is not None
                else self._table_active_dish_count(table.id)
            )
            if group is not None or active_dishes > 0:
                return QColor("#FFE0B2"), QColor("#EF6C00")
        return QColor("#D7CCC8"), QColor("#6D4C41")

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return

        wx, wy = self._transform.screen_to_world(event.x(), event.y())
        self.cursor_world_moved.emit(wx, wy)

        if self._scheduler is None:
            return

        # 1. Check robots first
        closest_robot: OmniRobot | None = None
        closest_dist = math.inf
        for robot in self._scheduler.robots:
            hit_radius = max(robot.radius + 0.1, 0.35)
            dist = math.hypot(wx - robot.x, wy - robot.y)
            if dist <= hit_radius and dist < closest_dist:
                closest_dist = dist
                closest_robot = robot
        if closest_robot is not None:
            self.robot_clicked.emit(closest_robot.id)
            return

        # 2. Check tables
        for table in reversed(self._scheduler.rmap.tables):
            if table.contains_point(wx, wy, pad=0.15):
                self.table_clicked.emit(table.id)
                return

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        wx, wy = self._transform.screen_to_world(event.x(), event.y())
        self.cursor_world_moved.emit(wx, wy)
        super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            if delta > 0:
                self.zoom_in()
            else:
                self.zoom_out()
            event.accept()
            return
        super().wheelEvent(event)

    # ------------------------------------------------------------------
    # Painting (back-to-front)
    # ------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)

        rmap = self._scheduler.rmap if self._scheduler is not None else None
        map_w = rmap.width if rmap is not None else DEFAULT_MAP_WIDTH
        map_h = rmap.height if rmap is not None else DEFAULT_MAP_HEIGHT

        cache_key = (
            self.width(),
            self.height(),
            self._debug.global_grid,
            id(rmap) if rmap is not None else 0,
            self._transform.scale,
        )
        if self._static_cache is None or self._static_cache_key != cache_key:
            pixmap = QPixmap(self.size())
            cache_painter = QPainter(pixmap)
            cache_painter.setRenderHint(QPainter.Antialiasing, True)
            cache_painter.fillRect(self.rect(), QColor("#ECEFF1"))
            floor_rect = self._transform.world_rect_to_screen(0.0, 0.0, map_w, map_h)
            cache_painter.fillRect(floor_rect, QColor("#FAFAFA"))
            self._draw_grid_and_axes(cache_painter, floor_rect, map_w, map_h)
            if self._scheduler is not None and rmap is not None:
                if self._debug.global_grid and self._global_grid_image is not None:
                    cache_painter.drawImage(floor_rect, self._global_grid_image)
                self._draw_parking_zone(cache_painter, rmap)
                self._draw_entrances(cache_painter, rmap)
                self._draw_pickup_waypoints(cache_painter, rmap)
                self._draw_service_waypoints(cache_painter, rmap)
                self._draw_walls(cache_painter, rmap)
            cache_painter.end()
            self._static_cache = pixmap
            self._static_cache_key = cache_key

        painter.drawPixmap(0, 0, self._static_cache)

        if self._scheduler is None or rmap is None:
            painter.end()
            return

        active_robot = self._active_robot()

        active_counts: dict[int, int] = {}
        for order in self._scheduler.active_orders():
            active_counts[order.table_id] = active_counts.get(order.table_id, 0) + 1

        # 3. Local Occupancy Grid layer (8m x 8m around active_robot)
        if self._debug.local_grid and active_robot is not None:
            self._draw_local_grid(painter, active_robot)

        # 5b. Tables & Chairs (with live occupancy & order count badges)
        self._draw_tables_and_chairs(painter, rmap, active_counts)

        # 6. Planned Path layer
        if self._debug.planned_path:
            self._draw_planned_paths(painter)

        # 7. LiDAR 360° layer
        if self._debug.lidar and active_robot is not None:
            self._draw_lidar(painter, active_robot)

        # 8. DWA Trajectories layer
        if self._debug.dwa_trajectories and active_robot is not None:
            self._draw_dwa_trajectories(painter, active_robot)

        # 9. PEOPLE (R = 0.25m)
        self._draw_people(painter)

        # 10. OmniRobot (R = 0.25m)
        self._draw_robots(painter)

        painter.end()

    def _draw_grid_and_axes(
        self,
        painter: QPainter,
        floor_rect: QRectF,
        map_w: float,
        map_h: float,
    ) -> None:
        painter.setPen(QPen(QColor("#D0D7DE"), 1.0))
        max_mx = int(math.floor(map_w))
        max_my = int(math.floor(map_h))

        for mx in range(1, max_mx + 1):
            painter.drawLine(
                self._transform.world_to_screen(float(mx), 0.0),
                self._transform.world_to_screen(float(mx), map_h),
            )
        for my in range(1, max_my + 1):
            painter.drawLine(
                self._transform.world_to_screen(0.0, float(my)),
                self._transform.world_to_screen(map_w, float(my)),
            )

        painter.setPen(QPen(QColor("#455A64"), 1.5))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(floor_rect)

        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QColor("#546E7A"))
        for mx in range(0, max_mx + 1):
            pt = self._transform.world_to_screen(float(mx), 0.0)
            lbl_rect = QRectF(pt.x() - 14.0, pt.y() + 4.0, 28.0, 16.0)
            painter.drawText(lbl_rect, Qt.AlignHCenter | Qt.AlignTop, str(mx))
        for my in range(0, max_my + 1):
            pt = self._transform.world_to_screen(0.0, float(my))
            lbl_rect = QRectF(pt.x() - 32.0, pt.y() - 8.0, 26.0, 16.0)
            painter.drawText(lbl_rect, Qt.AlignRight | Qt.AlignVCenter, str(my))

    def _draw_local_grid(self, painter: QPainter, robot: OmniRobot) -> None:
        lg = robot.local_grid
        # Semi-transparent blue for local LiDAR occupied cells: ARGB = (140, 30, 136, 229)
        argb_occ = (140 << 24) | (30 << 16) | (136 << 8) | 229
        img = _grid_to_argb_image(lg.grid, argb_occ)
        win_rect = self._transform.world_rect_to_screen(
            lg.origin_x, lg.origin_y, lg.size_meters, lg.size_meters
        )
        if img is not None:
            painter.drawImage(win_rect, img)

        painter.setBrush(Qt.NoBrush)
        painter.setPen(QPen(QColor("#1E88E5"), 1.5, Qt.DashLine))
        painter.drawRect(win_rect)

    def _draw_parking_zone(self, painter: QPainter, rmap: RestaurantMap) -> None:
        pz = rmap.kitchen.parking_zone
        if pz is None:
            return
        rect = self._transform.world_rect_to_screen(pz.x, pz.y, pz.w, pz.h)
        painter.setBrush(QBrush(QColor(0, 150, 136, 28)))
        painter.setPen(QPen(QColor("#00897B"), 1.5, Qt.DashLine))
        painter.drawRect(rect)

        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        painter.setPen(QColor("#00695C"))
        label_rect = QRectF(rect.left() + 4.0, rect.top() + 2.0, max(rect.width() - 8.0, 100.0), 16.0)
        painter.drawText(label_rect, Qt.AlignLeft | Qt.AlignTop, "PARKING")

        if self._scheduler is None:
            return
        slot_r_px = 0.25 * self._transform.scale
        painter.setFont(QFont("Segoe UI", 7))
        for idx, slot in enumerate(self._scheduler.parking_slots, start=1):
            center = self._transform.world_to_screen(slot.x, slot.y)
            painter.setPen(QPen(QColor("#2E7D32"), 1.2, Qt.DashLine))
            painter.setBrush(QBrush(QColor(46, 125, 50, 20)))
            painter.drawEllipse(center, slot_r_px, slot_r_px)
            painter.setPen(QColor("#2E7D32"))
            painter.drawText(
                QRectF(center.x() - 10.0, center.y() - 8.0, 20.0, 16.0),
                Qt.AlignCenter,
                f"S{idx}",
            )

    def _draw_entrances(self, painter: QPainter, rmap: RestaurantMap) -> None:
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        for ent in rmap.entrances:
            rect = self._transform.world_rect_to_screen(ent.x, ent.y, ent.w, ent.h)
            painter.setBrush(QBrush(QColor(255, 193, 7, 36)))
            painter.setPen(QPen(QColor("#F57F17"), 1.5, Qt.DashLine))
            painter.drawRect(rect)
            painter.setPen(QColor("#E65100"))
            painter.drawText(rect, Qt.AlignCenter, ent.id)

    def _draw_pickup_waypoints(self, painter: QPainter, rmap: RestaurantMap) -> None:
        assert self._scheduler is not None
        reserved = self._scheduler.reserved_waypoints
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        r_px = 7.0
        for wp in rmap.kitchen.pickup_waypoints:
            pt = self._transform.world_to_screen(wp.x, wp.y)
            is_reserved = wp.id in reserved
            fill = QColor("#FFB300") if is_reserved else QColor("#26A69A")
            border = QColor("#E65100") if is_reserved else QColor("#004D40")
            diamond = QPolygonF(
                [
                    QPointF(pt.x(), pt.y() - r_px),
                    QPointF(pt.x() + r_px, pt.y()),
                    QPointF(pt.x(), pt.y() + r_px),
                    QPointF(pt.x() - r_px, pt.y()),
                ]
            )
            painter.setPen(QPen(border, 1.8 if is_reserved else 1.4))
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(diamond)

            painter.setPen(QColor("#004D40") if not is_reserved else QColor("#BF360C"))
            painter.drawText(
                QRectF(pt.x() + r_px + 2.0, pt.y() - 9.0, 36.0, 18.0),
                Qt.AlignLeft | Qt.AlignVCenter,
                wp.id,
            )

    def _draw_service_waypoints(self, painter: QPainter, rmap: RestaurantMap) -> None:
        painter.setPen(QPen(QColor("#546E7A"), 1.4))
        painter.setBrush(QBrush(QColor("#FFFFFF")))
        for table in rmap.tables:
            pt = self._transform.world_to_screen(
                table.service_waypoint.x, table.service_waypoint.y
            )
            painter.drawEllipse(pt, 4.0, 4.0)

    def _draw_walls(self, painter: QPainter, rmap: RestaurantMap) -> None:
        painter.setPen(QPen(QColor("#263238"), 1.0))
        painter.setBrush(QBrush(QColor("#37474F")))
        for wall in rmap.walls:
            rect = self._transform.world_rect_to_screen(wall.x, wall.y, wall.w, wall.h)
            painter.drawRect(rect)

    def _draw_tables_and_chairs(
        self,
        painter: QPainter,
        rmap: RestaurantMap,
        active_counts: dict[int, int] | None = None,
    ) -> None:
        scale = self._transform.scale
        for table in rmap.tables:
            # Chairs
            painter.setPen(QPen(QColor("#5D4037"), 1.2))
            painter.setBrush(QBrush(QColor("#BCAAA4")))
            for chair in table.chairs:
                cpt = self._transform.world_to_screen(chair.x, chair.y)
                r_px = chair.r * scale
                painter.drawEllipse(cpt, r_px, r_px)

            # Table body
            fill, border = self._table_status_colors(table, active_counts)
            trect = self._transform.world_center_rect_to_screen(
                table.x, table.y, table.w, table.h
            )
            painter.setPen(QPen(border, 1.8))
            painter.setBrush(QBrush(fill))
            painter.drawRoundedRect(trect, 4.0, 4.0)

            # Table ID label
            painter.setFont(QFont("Segoe UI", 9, QFont.Bold))
            painter.setPen(QColor("#212121"))
            painter.drawText(trect, Qt.AlignCenter, f"T{table.id}")

            # Active dish count badge
            active_dishes = (
                active_counts.get(table.id, 0)
                if active_counts is not None
                else self._table_active_dish_count(table.id)
            )
            if active_dishes > 0:
                badge_r = 9.0
                badge_center = QPointF(trect.right() - 4.0, trect.top() + 4.0)
                painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
                painter.setBrush(QBrush(QColor("#E53935")))
                painter.drawEllipse(badge_center, badge_r, badge_r)
                painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
                painter.setPen(QColor("#FFFFFF"))
                painter.drawText(
                    QRectF(
                        badge_center.x() - badge_r,
                        badge_center.y() - badge_r,
                        2.0 * badge_r,
                        2.0 * badge_r,
                    ),
                    Qt.AlignCenter,
                    str(active_dishes),
                )

    def _draw_planned_paths(self, painter: QPainter) -> None:
        assert self._scheduler is not None
        for robot in self._scheduler.robots:
            if not robot.global_path:
                continue
            is_active = robot.id == self._active_robot_id
            if is_active:
                color = (
                    QColor("#1E88E5")
                    if robot.planner_type == PlannerType.ASTAR
                    else QColor("#FB8C00")
                )
                width = 2.6
            else:
                color = QColor(120, 144, 156, 150)
                width = 1.5

            pts = [self._transform.world_to_screen(p.x, p.y) for p in robot.global_path]
            painter.setPen(QPen(color, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(QPolygonF(pts))

    def _draw_lidar(self, painter: QPainter, robot: OmniRobot) -> None:
        scan = robot.last_scan
        if scan is None:
            return
        origin = self._transform.world_to_screen(scan.origin_x, scan.origin_y)

        normal_ray_pen = QPen(QColor(229, 57, 53, 45), 1.0)
        danger_ray_pen = QPen(QColor(255, 87, 34, 180), 1.6)

        for i in range(len(scan.ranges)):
            ex, ey = float(scan.endpoints[i, 0]), float(scan.endpoints[i, 1])
            end_pt = self._transform.world_to_screen(ex, ey)
            is_danger = bool(scan.hits[i] and scan.ranges[i] <= SAFETY_BRAKE_DISTANCE)
            painter.setPen(danger_ray_pen if is_danger else normal_ray_pen)
            painter.drawLine(origin, end_pt)

        # Hit dots
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor("#D32F2F")))
        for pt in scan.hit_points:
            spt = self._transform.world_to_screen(float(pt[0]), float(pt[1]))
            painter.drawEllipse(spt, 2.2, 2.2)

    def _draw_dwa_trajectories(self, painter: QPainter, robot: OmniRobot) -> None:
        trajs = robot.dwa_trajectories
        if not trajs:
            return

        best_admissible = None
        best_score = -math.inf
        for traj in trajs:
            pts_arr = traj.points
            if len(pts_arr) < 2:
                continue
            qpts = [
                self._transform.world_to_screen(float(p[0]), float(p[1]))
                for p in pts_arr
            ]
            poly = QPolygonF(qpts)
            if traj.admissible:
                painter.setPen(QPen(QColor(67, 160, 71, 95), 1.2))
                if traj.score > best_score:
                    best_score = traj.score
                    best_admissible = poly
            else:
                painter.setPen(QPen(QColor(229, 57, 53, 70), 1.0))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(poly)

        if best_admissible is not None:
            painter.setPen(QPen(QColor("#00BCD4"), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPolyline(best_admissible)

    def _person_colors(self, person: Person) -> tuple[QColor, QColor]:
        if person.is_roaming:
            return QColor("#FF9800"), QColor("#E65100")
        if person.state == PersonState.ENTERING:
            return QColor("#29B6F6"), QColor("#0277BD")
        if person.state == PersonState.SEATED_WAITING:
            return QColor("#AB47BC"), QColor("#6A1B9A")
        if person.state == PersonState.EATING:
            return QColor("#66BB6A"), QColor("#2E7D32")
        if person.state == PersonState.EXITING:
            return QColor("#26A69A"), QColor("#00695C")
        return QColor("#90A4AE"), QColor("#455A64")

    def _draw_people(self, painter: QPainter) -> None:
        assert self._scheduler is not None
        scale = self._transform.scale
        painter.setFont(QFont("Segoe UI", 6, QFont.Bold))
        for person in self._scheduler.all_people():
            center = self._transform.world_to_screen(person.x, person.y)
            r_px = person.radius * scale
            fill, border = self._person_colors(person)
            painter.setPen(QPen(border, 1.5))
            painter.setBrush(QBrush(fill))
            painter.drawEllipse(center, r_px, r_px)

            if person.is_roaming:
                painter.setPen(QColor("#212121"))
                painter.drawText(
                    QRectF(center.x() - 20.0, center.y() - r_px - 13.0, 40.0, 12.0),
                    Qt.AlignCenter,
                    "PEOPLE",
                )

    def _draw_robots(self, painter: QPainter) -> None:
        assert self._scheduler is not None
        scale = self._transform.scale
        for robot in self._scheduler.robots:
            center = self._transform.world_to_screen(robot.x, robot.y)
            r_px = robot.radius * scale
            is_active = robot.id == self._active_robot_id
            is_estop = (
                robot.last_safety_brake is not None
                and robot.last_safety_brake.emergency_stop
            )

            # Selection ring
            if is_active:
                painter.setPen(QPen(QColor("#00B0FF"), 2.4))
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(center, r_px + 4.0, r_px + 4.0)

            # 3 omni-wheels spaced at 120 deg in Body Frame (60, 180, 300 deg)
            wheel_dist = robot.radius * 0.88
            wheel_len_px = max(4.0, robot.radius * 0.42 * scale)
            wheel_thick_px = max(2.2, robot.radius * 0.18 * scale)
            painter.setPen(QPen(QColor("#102027"), 1.0))
            painter.setBrush(QBrush(QColor("#263238")))
            for rel_angle in (math.pi / 3.0, math.pi, 5.0 * math.pi / 3.0):
                phi = robot.theta + rel_angle
                wx = robot.x + wheel_dist * math.cos(phi)
                wy = robot.y + wheel_dist * math.sin(phi)
                w_center = self._transform.world_to_screen(wx, wy)
                painter.save()
                painter.translate(w_center)
                # Wheel rolling tangent is perpendicular to radial phi; on screen +Y is down.
                painter.rotate(-math.degrees(phi))
                painter.drawRoundedRect(
                    QRectF(
                        -wheel_thick_px / 2.0,
                        -wheel_len_px / 2.0,
                        wheel_thick_px,
                        wheel_len_px,
                    ),
                    1.2,
                    1.2,
                )
                painter.restore()

            # Robot body
            if is_estop:
                border_color = QColor("#D32F2F")
                border_w = 2.6
                fill_color = QColor("#FFCDD2")
            elif robot.is_manual:
                border_color = QColor("#FF6F00")
                border_w = 2.4
                fill_color = QColor("#FFE082")
            else:
                border_color = QColor("#1565C0") if is_active else QColor("#37474F")
                border_w = 2.0
                fill_color = QColor("#90CAF9") if is_active else QColor("#B0BEC5")

            painter.setPen(QPen(border_color, border_w))
            painter.setBrush(QBrush(fill_color))
            painter.drawEllipse(center, r_px, r_px)

            # Body Frame axes (+X_R red with 'X' label, +Y_R green with 'Y' label)
            if self._debug.body_frame:
                axis_len = robot.radius * 1.55
                label_len = axis_len + 0.12
                cos_t = math.cos(robot.theta)
                sin_t = math.sin(robot.theta)
                cos_y = math.cos(robot.theta + math.pi / 2.0)
                sin_y = math.sin(robot.theta + math.pi / 2.0)

                x_tip = self._transform.world_to_screen(
                    robot.x + axis_len * cos_t,
                    robot.y + axis_len * sin_t,
                )
                y_tip = self._transform.world_to_screen(
                    robot.x + axis_len * cos_y,
                    robot.y + axis_len * sin_y,
                )
                _draw_arrow(painter, center, x_tip, QColor("#E53935"), width=2.0, head_len=5.0)
                _draw_arrow(painter, center, y_tip, QColor("#43A047"), width=2.0, head_len=5.0)

                x_lbl = self._transform.world_to_screen(
                    robot.x + label_len * cos_t,
                    robot.y + label_len * sin_t,
                )
                y_lbl = self._transform.world_to_screen(
                    robot.x + label_len * cos_y,
                    robot.y + label_len * sin_y,
                )
                painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
                painter.setPen(QColor("#C62828"))
                painter.drawText(
                    QRectF(x_lbl.x() - 7.0, x_lbl.y() - 7.0, 14.0, 14.0),
                    Qt.AlignCenter,
                    "X",
                )
                painter.setPen(QColor("#2E7D32"))
                painter.drawText(
                    QRectF(y_lbl.x() - 7.0, y_lbl.y() - 7.0, 14.0, 14.0),
                    Qt.AlignCenter,
                    "Y",
                )

            # Label: ID + tray count
            painter.setFont(QFont("Segoe UI", 7, QFont.Bold))
            painter.setPen(QColor("#1A237E"))
            painter.drawText(
                QRectF(center.x() - 28.0, center.y() + r_px + 2.0, 56.0, 14.0),
                Qt.AlignHCenter | Qt.AlignTop,
                f"{robot.id} ({robot.tray_count}/3)",
            )
