"""Real-time PyQt5 simulation canvas widget for restaurant_robot_sim."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PyQt5.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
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
from core.occupancy_grid import CELL_FREE, CELL_OCCUPIED
from core.omni_robot import OmniRobot
from core.slam_mapper import CELL_UNKNOWN
from core.task_scheduler import SimPhase, TaskScheduler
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


def _slam_grid_to_argb_image(state_grid: np.ndarray) -> QImage | None:
    """Convert a 2D uint8 SLAM state grid (0=FREE, 1=OCC, 2=UNKNOWN) to a flipped ARGB32 QImage."""
    if state_grid.ndim != 2 or state_grid.size == 0:
        return None
    rows, cols = state_grid.shape
    flipped = np.ascontiguousarray(state_grid[::-1, :])
    argb = np.zeros((rows, cols), dtype=np.uint32)
    # CELL_UNKNOWN: cool slate #CFD8DC, alpha 230
    argb[flipped == CELL_UNKNOWN] = np.uint32((230 << 24) | (0xCF << 16) | (0xD8 << 8) | 0xDC)
    # CELL_FREE: clean white #FFFFFF, alpha 255
    argb[flipped == CELL_FREE] = np.uint32((255 << 24) | (0xFF << 16) | (0xFF << 8) | 0xFF)
    # CELL_OCCUPIED: dark slate #263238, alpha 255
    argb[flipped == CELL_OCCUPIED] = np.uint32((255 << 24) | (0x26 << 16) | (0x32 << 8) | 0x38)
    img = QImage(
        argb.data,
        cols,
        rows,
        cols * 4,
        QImage.Format_ARGB32,
    )
    return img.copy()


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


def _draw_arrow_pen(
    painter: QPainter,
    start: QPointF,
    tip: QPointF,
    pen: QPen,
    head_len: float = 6.0,
) -> None:
    """Draw a line segment with an arrowhead at tip using a pre-allocated QPen."""
    painter.setPen(pen)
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
    tx = tip.x()
    ty = tip.y()
    wing_w = head_len * 0.55
    wing1 = QPointF(tx - head_len * ux + wing_w * px, ty - head_len * uy + wing_w * py)
    wing2 = QPointF(tx - head_len * ux - wing_w * px, ty - head_len * uy - wing_w * py)
    painter.drawLine(tip, wing1)
    painter.drawLine(tip, wing2)


def _draw_arrow(
    painter: QPainter,
    start: QPointF,
    tip: QPointF,
    color: QColor,
    width: float = 2.0,
    head_len: float = 6.0,
) -> None:
    """Draw a line segment with an arrowhead at tip in screen coordinates."""
    _draw_arrow_pen(
        painter,
        start,
        tip,
        QPen(color, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin),
        head_len=head_len,
    )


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
        self._tables_cache: QPixmap | None = None
        self._tables_cache_key: (
            tuple[int, int, float, int, tuple[tuple[int, int, int, int], ...]] | None
        ) = None
        self._init_paint_resources()
        self._update_canvas_size()

    def _init_paint_resources(self) -> None:
        """Pre-allocate reusable QFont, QPen, QBrush, and QColor instances."""
        # Fonts
        self._font_grid = QFont("Segoe UI", 8)
        self._font_parking = QFont("Segoe UI", 8, QFont.Bold)
        self._font_slot = QFont("Segoe UI", 7)
        self._font_table = QFont("Segoe UI", 9, QFont.Bold)
        self._font_badge = QFont("Segoe UI", 7, QFont.Bold)
        self._font_person = QFont("Segoe UI", 6, QFont.Bold)
        self._font_axis = QFont("Segoe UI", 8, QFont.Bold)
        self._font_robot = QFont("Segoe UI", 7, QFont.Bold)

        # Static/overlay pens & brushes
        self._local_grid_pen = QPen(QColor("#1E88E5"), 1.5, Qt.DashLine)
        self._frontier_pen = QPen(QColor("#004D40"), 1.0)
        self._frontier_brush = QBrush(QColor("#00BFA5"))

        # Table & chair pens/brushes
        self._chair_pen = QPen(QColor("#5D4037"), 1.2)
        self._chair_brush = QBrush(QColor("#BCAAA4"))
        self._table_label_pen = QColor("#212121")
        self._badge_pen = QPen(QColor("#FFFFFF"), 1.2)
        self._badge_brush = QBrush(QColor("#E53935"))
        self._badge_text_pen = QColor("#FFFFFF")

        self._table_eating_colors = (QColor("#C8E6C9"), QColor("#2E7D32"))
        self._table_active_colors = (QColor("#FFE0B2"), QColor("#EF6C00"))
        self._table_idle_colors = (QColor("#D7CCC8"), QColor("#6D4C41"))
        self._table_eating_style = (
            QPen(self._table_eating_colors[1], 1.8),
            QBrush(self._table_eating_colors[0]),
        )
        self._table_active_style = (
            QPen(self._table_active_colors[1], 1.8),
            QBrush(self._table_active_colors[0]),
        )
        self._table_idle_style = (
            QPen(self._table_idle_colors[1], 1.8),
            QBrush(self._table_idle_colors[0]),
        )

        # Planned paths
        self._path_astar_pen = QPen(
            QColor("#1E88E5"), 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._path_dijkstra_pen = QPen(
            QColor("#FB8C00"), 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._path_inactive_pen = QPen(
            QColor(120, 144, 156, 150), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )

        # LiDAR
        self._lidar_normal_pen = QPen(QColor(229, 57, 53, 45), 1.0)
        self._lidar_danger_pen = QPen(QColor(255, 87, 34, 180), 1.6)
        self._lidar_hit_pen = QPen(QColor("#D32F2F"), 4.4, Qt.SolidLine, Qt.RoundCap)

        # DWA trajectories
        self._dwa_admissible_pen = QPen(QColor(67, 160, 71, 95), 1.2)
        self._dwa_blocked_pen = QPen(QColor(229, 57, 53, 70), 1.0)
        self._dwa_best_pen = QPen(
            QColor("#00BCD4"), 2.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )

        # People
        self._person_label_pen = QColor("#212121")
        self._person_roaming_style = (
            QPen(QColor("#E65100"), 1.5),
            QBrush(QColor("#FF9800")),
        )
        self._person_state_styles: dict[PersonState, tuple[QPen, QBrush]] = {
            PersonState.ENTERING: (
                QPen(QColor("#0277BD"), 1.5),
                QBrush(QColor("#29B6F6")),
            ),
            PersonState.SEATED_WAITING: (
                QPen(QColor("#6A1B9A"), 1.5),
                QBrush(QColor("#AB47BC")),
            ),
            PersonState.EATING: (
                QPen(QColor("#2E7D32"), 1.5),
                QBrush(QColor("#66BB6A")),
            ),
            PersonState.EXITING: (
                QPen(QColor("#00695C"), 1.5),
                QBrush(QColor("#26A69A")),
            ),
        }
        self._person_default_style = (
            QPen(QColor("#455A64"), 1.5),
            QBrush(QColor("#90A4AE")),
        )

        # Robots
        self._selection_ring_pen = QPen(QColor("#00B0FF"), 2.4)
        self._wheel_pen = QPen(QColor("#102027"), 1.0)
        self._wheel_brush = QBrush(QColor("#263238"))
        self._robot_estop_pen = QPen(QColor("#D32F2F"), 2.6)
        self._robot_estop_brush = QBrush(QColor("#FFCDD2"))
        self._robot_manual_pen = QPen(QColor("#FF6F00"), 2.4)
        self._robot_manual_brush = QBrush(QColor("#FFE082"))
        self._robot_active_pen = QPen(QColor("#1565C0"), 2.0)
        self._robot_active_brush = QBrush(QColor("#90CAF9"))
        self._robot_idle_pen = QPen(QColor("#37474F"), 2.0)
        self._robot_idle_brush = QBrush(QColor("#B0BEC5"))
        self._axis_x_pen = QPen(
            QColor("#E53935"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._axis_y_pen = QPen(
            QColor("#43A047"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._axis_x_label_pen = QColor("#C62828")
        self._axis_y_label_pen = QColor("#2E7D32")
        self._robot_label_pen = QColor("#1A237E")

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
        self._tables_cache = None
        self._tables_cache_key = None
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
        self._tables_cache = None
        self._tables_cache_key = None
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
                return self._table_eating_colors
            active_dishes = (
                active_counts.get(table.id, 0)
                if active_counts is not None
                else self._table_active_dish_count(table.id)
            )
            if group is not None or active_dishes > 0:
                return self._table_active_colors
        return self._table_idle_colors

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
        # Keep Antialiasing OFF while blitting pixmaps, local grid, and LiDAR.
        painter.setRenderHint(QPainter.Antialiasing, False)

        rmap = self._scheduler.rmap if self._scheduler is not None else None
        map_w = rmap.width if rmap is not None else DEFAULT_MAP_WIDTH
        map_h = rmap.height if rmap is not None else DEFAULT_MAP_HEIGHT
        floor_rect = self._transform.world_rect_to_screen(0.0, 0.0, map_w, map_h)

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

        # 3. Local Occupancy Grid layer (8m x 8m around active_robot) - AA OFF
        if self._debug.local_grid and active_robot is not None:
            self._draw_local_grid(painter, active_robot)

        # 5b. Tables & Chairs (cached transparent pixmap) - AA OFF on blit
        self._draw_tables_and_chairs(painter, rmap, active_counts)

        # 6. Planned Path layer - AA ON
        if self._debug.planned_path:
            painter.setRenderHint(QPainter.Antialiasing, True)
            self._draw_planned_paths(painter)

        # 7. LiDAR 360° layer - AA OFF (always show explorer LiDAR during MAPPING)
        if self._scheduler.phase == SimPhase.MAPPING:
            explorer = (
                self._scheduler.get_robot(self._scheduler.slam_robot_id)
                if self._scheduler.slam_robot_id is not None
                else None
            )
            if explorer is not None:
                painter.setRenderHint(QPainter.Antialiasing, False)
                self._draw_lidar(painter, explorer)
            elif self._debug.lidar and active_robot is not None:
                painter.setRenderHint(QPainter.Antialiasing, False)
                self._draw_lidar(painter, active_robot)
        elif self._debug.lidar and active_robot is not None:
            painter.setRenderHint(QPainter.Antialiasing, False)
            self._draw_lidar(painter, active_robot)

        # 8-10. Vector overlays, people, and robots - AA ON
        painter.setRenderHint(QPainter.Antialiasing, True)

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
        painter.setPen(self._local_grid_pen)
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
        w_px = self.width()
        h_px = self.height()
        t = self._transform
        mx, my, mh, scale = t.margin_x, t.margin_y, t.map_height, t.scale

        table_states: list[tuple[int, int, int, int]] = []
        table_styles: list[tuple[Table, QPen, QBrush, int]] = []
        for table in rmap.tables:
            active_dishes = (
                active_counts.get(table.id, 0)
                if active_counts is not None
                else self._table_active_dish_count(table.id)
            )
            fill, border = self._table_status_colors(table, active_counts)
            if fill is self._table_eating_colors[0]:
                tpen, tbrush = self._table_eating_style
            elif fill is self._table_active_colors[0]:
                tpen, tbrush = self._table_active_style
            else:
                tpen, tbrush = self._table_idle_style
            table_states.append((table.id, fill.rgb(), border.rgb(), active_dishes))
            table_styles.append((table, tpen, tbrush, active_dishes))

        cache_key = (w_px, h_px, scale, id(rmap), tuple(table_states))
        if self._tables_cache is None or self._tables_cache_key != cache_key:
            pixmap = QPixmap(w_px, h_px)
            pixmap.fill(Qt.transparent)
            tp = QPainter(pixmap)
            tp.setRenderHint(QPainter.Antialiasing, True)

            chair_pen = self._chair_pen
            chair_brush = self._chair_brush
            table_font = self._font_table
            table_label_pen = self._table_label_pen
            badge_pen = self._badge_pen
            badge_brush = self._badge_brush
            badge_font = self._font_badge
            badge_text_pen = self._badge_text_pen

            for table, tpen, tbrush, active_dishes in table_styles:
                # Chairs
                tp.setPen(chair_pen)
                tp.setBrush(chair_brush)
                for chair in table.chairs:
                    r_px = chair.r * scale
                    tp.drawEllipse(
                        QPointF(mx + chair.x * scale, my + (mh - chair.y) * scale),
                        r_px,
                        r_px,
                    )

                # Table body
                half_w = table.w * 0.5
                half_h = table.h * 0.5
                trect = QRectF(
                    mx + (table.x - half_w) * scale,
                    my + (mh - (table.y + half_h)) * scale,
                    table.w * scale,
                    table.h * scale,
                )
                tp.setPen(tpen)
                tp.setBrush(tbrush)
                tp.drawRoundedRect(trect, 4.0, 4.0)

                # Table ID label
                tp.setFont(table_font)
                tp.setPen(table_label_pen)
                tp.drawText(trect, Qt.AlignCenter, f"T{table.id}")

                # Active dish count badge
                if active_dishes > 0:
                    badge_r = 9.0
                    bc_x = trect.right() - 4.0
                    bc_y = trect.top() + 4.0
                    tp.setPen(badge_pen)
                    tp.setBrush(badge_brush)
                    tp.drawEllipse(QPointF(bc_x, bc_y), badge_r, badge_r)
                    tp.setFont(badge_font)
                    tp.setPen(badge_text_pen)
                    tp.drawText(
                        QRectF(bc_x - badge_r, bc_y - badge_r, 2.0 * badge_r, 2.0 * badge_r),
                        Qt.AlignCenter,
                        str(active_dishes),
                    )

            tp.end()
            self._tables_cache = pixmap
            self._tables_cache_key = cache_key

        painter.drawPixmap(0, 0, self._tables_cache)

    def _draw_planned_paths(self, painter: QPainter) -> None:
        assert self._scheduler is not None
        t = self._transform
        mx, my, mh, s = t.margin_x, t.margin_y, t.map_height, t.scale
        painter.setBrush(Qt.NoBrush)
        for robot in self._scheduler.robots:
            path = robot.global_path
            if not path:
                continue
            if robot.id == self._active_robot_id:
                pen = (
                    self._path_astar_pen
                    if robot.planner_type == PlannerType.ASTAR
                    else self._path_dijkstra_pen
                )
            else:
                pen = self._path_inactive_pen

            pts = [QPointF(mx + p.x * s, my + (mh - p.y) * s) for p in path]
            painter.setPen(pen)
            painter.drawPolyline(QPolygonF(pts))

    def _draw_lidar(self, painter: QPainter, robot: OmniRobot) -> None:
        scan = robot.last_scan
        if scan is None:
            return
        t = self._transform
        mx, my, mh, s = t.margin_x, t.margin_y, t.map_height, t.scale
        ox = mx + scan.origin_x * s
        oy = my + (mh - scan.origin_y) * s

        normal_lines: list[QLineF] = []
        danger_lines: list[QLineF] = []
        ranges = scan.ranges
        hits = scan.hits
        endpoints = scan.endpoints
        for i in range(len(ranges)):
            ex = mx + float(endpoints[i, 0]) * s
            ey = my + (mh - float(endpoints[i, 1])) * s
            line = QLineF(ox, oy, ex, ey)
            if hits[i] and ranges[i] <= SAFETY_BRAKE_DISTANCE:
                danger_lines.append(line)
            else:
                normal_lines.append(line)

        if normal_lines:
            painter.setPen(self._lidar_normal_pen)
            painter.drawLines(normal_lines)
        if danger_lines:
            painter.setPen(self._lidar_danger_pen)
            painter.drawLines(danger_lines)

        # Hit dots batched via drawPoints with round-cap thick pen
        hit_points = scan.hit_points
        if len(hit_points) > 0:
            pts = QPolygonF(
                [QPointF(mx + float(pt[0]) * s, my + (mh - float(pt[1])) * s) for pt in hit_points]
            )
            painter.setPen(self._lidar_hit_pen)
            painter.drawPoints(pts)

    def _draw_dwa_trajectories(self, painter: QPainter, robot: OmniRobot) -> None:
        trajs = robot.dwa_trajectories
        if not trajs:
            return
        t = self._transform
        mx, my, mh, s = t.margin_x, t.margin_y, t.map_height, t.scale
        painter.setBrush(Qt.NoBrush)

        best_admissible = None
        best_score = -math.inf
        for traj in trajs:
            pts_arr = traj.points
            if len(pts_arr) < 2:
                continue
            qpts = [
                QPointF(mx + float(p[0]) * s, my + (mh - float(p[1])) * s)
                for p in pts_arr
            ]
            poly = QPolygonF(qpts)
            if traj.admissible:
                painter.setPen(self._dwa_admissible_pen)
                if traj.score > best_score:
                    best_score = traj.score
                    best_admissible = poly
            else:
                painter.setPen(self._dwa_blocked_pen)
            painter.drawPolyline(poly)

        if best_admissible is not None:
            painter.setPen(self._dwa_best_pen)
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
        t = self._transform
        mx, my, mh, s = t.margin_x, t.margin_y, t.map_height, t.scale
        painter.setFont(self._font_person)
        roaming_style = self._person_roaming_style
        state_styles = self._person_state_styles
        default_style = self._person_default_style
        label_pen = self._person_label_pen

        for person in self._scheduler.all_people():
            cx = mx + person.x * s
            cy = my + (mh - person.y) * s
            r_px = person.radius * s
            if person.is_roaming:
                pen, brush = roaming_style
            else:
                pen, brush = state_styles.get(person.state, default_style)
            painter.setPen(pen)
            painter.setBrush(brush)
            painter.drawEllipse(QPointF(cx, cy), r_px, r_px)

            if person.is_roaming:
                painter.setPen(label_pen)
                painter.drawText(
                    QRectF(cx - 20.0, cy - r_px - 13.0, 40.0, 12.0),
                    Qt.AlignCenter,
                    "PEOPLE",
                )

    def _draw_robots(self, painter: QPainter) -> None:
        assert self._scheduler is not None
        t = self._transform
        mx, my, mh, s = t.margin_x, t.margin_y, t.map_height, t.scale
        wheel_angles = (math.pi / 3.0, math.pi, 5.0 * math.pi / 3.0)
        draw_body_frame = self._debug.body_frame
        active_robot_id = self._active_robot_id

        for robot in self._scheduler.robots:
            rx_w = robot.x
            ry_w = robot.y
            cx = mx + rx_w * s
            cy = my + (mh - ry_w) * s
            center = QPointF(cx, cy)
            r_px = robot.radius * s
            is_active = robot.id == active_robot_id
            is_estop = (
                robot.last_safety_brake is not None
                and robot.last_safety_brake.emergency_stop
            )

            # Selection ring
            if is_active:
                painter.setPen(self._selection_ring_pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawEllipse(center, r_px + 4.0, r_px + 4.0)

            # 3 omni-wheels spaced at 120 deg in Body Frame (60, 180, 300 deg)
            # Draw directly as rotated 4-corner QPolygonF without save/translate/rotate/restore.
            wheel_dist = robot.radius * 0.88
            half_len = max(4.0, robot.radius * 0.42 * s) * 0.5
            half_thick = max(2.2, robot.radius * 0.18 * s) * 0.5
            theta = robot.theta
            painter.setPen(self._wheel_pen)
            painter.setBrush(self._wheel_brush)
            for rel_angle in wheel_angles:
                phi = theta + rel_angle
                cos_p = math.cos(phi)
                sin_p = math.sin(phi)
                wcx = mx + (rx_w + wheel_dist * cos_p) * s
                wcy = my + (mh - (ry_w + wheel_dist * sin_p)) * s
                # In screen coords (+Y down): radial=(cos_p, -sin_p), tangent=(sin_p, cos_p)
                rad_x = cos_p * half_thick
                rad_y = -sin_p * half_thick
                tan_x = sin_p * half_len
                tan_y = cos_p * half_len
                poly = QPolygonF(
                    [
                        QPointF(wcx - rad_x - tan_x, wcy - rad_y - tan_y),
                        QPointF(wcx + rad_x - tan_x, wcy + rad_y - tan_y),
                        QPointF(wcx + rad_x + tan_x, wcy + rad_y + tan_y),
                        QPointF(wcx - rad_x + tan_x, wcy - rad_y + tan_y),
                    ]
                )
                painter.drawPolygon(poly)

            # Robot body
            if is_estop:
                painter.setPen(self._robot_estop_pen)
                painter.setBrush(self._robot_estop_brush)
            elif robot.is_manual:
                painter.setPen(self._robot_manual_pen)
                painter.setBrush(self._robot_manual_brush)
            elif is_active:
                painter.setPen(self._robot_active_pen)
                painter.setBrush(self._robot_active_brush)
            else:
                painter.setPen(self._robot_idle_pen)
                painter.setBrush(self._robot_idle_brush)

            painter.drawEllipse(center, r_px, r_px)

            # Body Frame axes (+X_R red with 'X' label, +Y_R green with 'Y' label)
            if draw_body_frame:
                axis_len = robot.radius * 1.55
                label_len = axis_len + 0.12
                cos_t = math.cos(theta)
                sin_t = math.sin(theta)
                # +Y_R is theta + pi/2 => (cos_y, sin_y) = (-sin_t, cos_t)
                cos_y = -sin_t
                sin_y = cos_t

                x_tip = QPointF(
                    mx + (rx_w + axis_len * cos_t) * s,
                    my + (mh - (ry_w + axis_len * sin_t)) * s,
                )
                y_tip = QPointF(
                    mx + (rx_w + axis_len * cos_y) * s,
                    my + (mh - (ry_w + axis_len * sin_y)) * s,
                )
                _draw_arrow_pen(painter, center, x_tip, self._axis_x_pen, head_len=5.0)
                _draw_arrow_pen(painter, center, y_tip, self._axis_y_pen, head_len=5.0)

                x_lbl_x = mx + (rx_w + label_len * cos_t) * s
                x_lbl_y = my + (mh - (ry_w + label_len * sin_t)) * s
                y_lbl_x = mx + (rx_w + label_len * cos_y) * s
                y_lbl_y = my + (mh - (ry_w + label_len * sin_y)) * s
                painter.setFont(self._font_axis)
                painter.setPen(self._axis_x_label_pen)
                painter.drawText(
                    QRectF(x_lbl_x - 7.0, x_lbl_y - 7.0, 14.0, 14.0),
                    Qt.AlignCenter,
                    "X",
                )
                painter.setPen(self._axis_y_label_pen)
                painter.drawText(
                    QRectF(y_lbl_x - 7.0, y_lbl_y - 7.0, 14.0, 14.0),
                    Qt.AlignCenter,
                    "Y",
                )

            # Label: ID + tray count
            painter.setFont(self._font_robot)
            painter.setPen(self._robot_label_pen)
            painter.drawText(
                QRectF(cx - 28.0, cy + r_px + 2.0, 56.0, 14.0),
                Qt.AlignHCenter | Qt.AlignTop,
                f"{robot.id} ({robot.tray_count}/3)",
            )
