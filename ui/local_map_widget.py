"""RViz-style PyQt5 local costmap & LiDAR viewer for an OmniRobot."""

from __future__ import annotations

import math

import numpy as np
from PyQt5.QtCore import QLineF, QPointF, QRectF, Qt
from PyQt5.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.models import (
    DWA_CLEARANCE_MIN,
    LIDAR_MAX_RANGE,
    LOCAL_GRID_SIZE_METERS,
    ROBOT_RADIUS,
    SAFETY_BRAKE_DISTANCE,
    PlannerType,
)
from core.omni_robot import OmniRobot
from ui.sim_canvas import _draw_arrow_pen, _grid_to_argb_image

_LOCAL_OCCUPIED_ARGB = 0xAA37474F  # Semi-opaque slate-charcoal for occupied cells
_VIEW_MARGIN_PX = 8.0


def _compute_scan_stats(robot: OmniRobot | None) -> tuple[float | None, int]:
    """Return (min_range_m, hit_count) from robot.last_scan using only hits==True."""
    if robot is None or robot.last_scan is None:
        return (None, 0)
    scan = robot.last_scan
    hits = scan.hits
    if hits.size == 0:
        return (None, 0)
    hit_count = int(np.count_nonzero(hits))
    if hit_count == 0:
        return (None, 0)
    min_range = float(np.min(scan.ranges[hits]))
    return (min_range, hit_count)


class LocalMapWidget(QWidget):
    """High-performance local occupancy grid (8m x 8m) and LiDAR viewer."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(320, 320)
        self.resize(380, 380)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        self._robot: OmniRobot | None = None
        self._heading_up: bool = False
        self._show_lidar: bool = True
        self._show_dwa_path: bool = True
        self._show_safety_rings: bool = True
        self._min_range: float | None = None
        self._hit_count: int = 0

        self._init_paint_resources()

    def _init_paint_resources(self) -> None:
        """Pre-allocate reusable QColor, QPen, QBrush, and QFont instances."""
        self._bg_color = QColor("#F8FAFC")
        self._border_pen = QPen(QColor("#CBD5E1"), 1.0)
        self._grid_pen = QPen(QColor("#E2E8F0"), 1.0, Qt.SolidLine)
        self._grid_axis_pen = QPen(QColor("#CBD5E1"), 1.0, Qt.DotLine)
        self._local_bounds_pen = QPen(QColor("#64748B"), 1.2, Qt.DashLine)

        # Safety rings
        self._ring_lidar_pen = QPen(QColor(100, 116, 139, 130), 1.0, Qt.DashLine)
        self._ring_dwa_pen = QPen(QColor(245, 158, 11, 210), 1.3, Qt.DashLine)
        self._ring_brake_pen = QPen(QColor(220, 38, 38, 220), 1.4, Qt.DashLine)

        # Planned paths
        self._path_astar_pen = QPen(
            QColor("#1E88E5"), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._path_dijkstra_pen = QPen(
            QColor("#FB8C00"), 2.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )

        # DWA trajectories
        self._dwa_admissible_pen = QPen(QColor(67, 160, 71, 115), 1.2)
        self._dwa_blocked_pen = QPen(QColor(229, 57, 53, 85), 1.0)
        self._dwa_best_pen = QPen(
            QColor("#00BCD4"), 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )

        # LiDAR rays & hit dots
        self._lidar_normal_pen = QPen(QColor(229, 57, 53, 52), 1.0)
        self._lidar_danger_pen = QPen(QColor(255, 87, 34, 200), 1.6)
        self._lidar_hit_pen = QPen(QColor("#D32F2F"), 4.0, Qt.SolidLine, Qt.RoundCap)

        # Robot body & axes
        self._wheel_pen = QPen(QColor("#102027"), 1.0)
        self._wheel_brush = QBrush(QColor("#263238"))
        self._robot_estop_pen = QPen(QColor("#D32F2F"), 2.4)
        self._robot_estop_brush = QBrush(QColor("#FFCDD2"))
        self._robot_manual_pen = QPen(QColor("#FF6F00"), 2.2)
        self._robot_manual_brush = QBrush(QColor("#FFE082"))
        self._robot_auto_pen = QPen(QColor("#1565C0"), 2.0)
        self._robot_auto_brush = QBrush(QColor("#90CAF9"))
        self._axis_x_pen = QPen(
            QColor("#E53935"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._axis_y_pen = QPen(
            QColor("#43A047"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )

        # Placeholder & HUD text
        self._font_placeholder = QFont("Segoe UI", 10)
        self._placeholder_pen = QColor("#64748B")
        self._font_hud = QFont("Segoe UI", 8, QFont.Bold)
        self._hud_bg_brush = QBrush(QColor(255, 255, 255, 205))
        self._hud_border_pen = QPen(QColor("#CBD5E1"), 1.0)
        self._hud_text_pen = QColor("#334155")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def heading_up(self) -> bool:
        """Return True when the local view rotates so robot +X points straight up."""
        return self._heading_up

    @property
    def min_range(self) -> float | None:
        """Return minimum hit range in meters from the latest LiDAR scan, or None."""
        return self._min_range

    @property
    def hit_count(self) -> int:
        """Return number of valid LiDAR hits in the latest scan."""
        return self._hit_count

    def set_robot(self, robot: OmniRobot | None) -> None:
        """Set the robot to inspect and schedule repaint if visible."""
        self._robot = robot
        self._min_range, self._hit_count = _compute_scan_stats(robot)
        if self.isVisible():
            self.update()

    def set_heading_up(self, enabled: bool) -> None:
        """Toggle Heading-Up (+X up) vs World-Up orientation."""
        flag = bool(enabled)
        if self._heading_up != flag:
            self._heading_up = flag
            if self.isVisible():
                self.update()

    def set_show_lidar(self, enabled: bool) -> None:
        """Toggle LiDAR rays and hit points overlay."""
        flag = bool(enabled)
        if self._show_lidar != flag:
            self._show_lidar = flag
            if self.isVisible():
                self.update()

    def set_show_dwa_path(self, enabled: bool) -> None:
        """Toggle global planned path and DWA trajectories overlay."""
        flag = bool(enabled)
        if self._show_dwa_path != flag:
            self._show_dwa_path = flag
            if self.isVisible():
                self.update()

    def set_show_safety_rings(self, enabled: bool) -> None:
        """Toggle LiDAR max range, DWA clearance, and safety brake rings."""
        flag = bool(enabled)
        if self._show_safety_rings != flag:
            self._show_safety_rings = flag
            if self.isVisible():
                self.update()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        painter.fillRect(QRectF(0.0, 0.0, w, h), self._bg_color)

        robot = self._robot
        if robot is None:
            painter.setFont(self._font_placeholder)
            painter.setPen(self._placeholder_pen)
            painter.drawText(QRectF(0.0, 0.0, w, h), Qt.AlignCenter, "Chưa chọn robot")
            painter.setPen(self._border_pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))
            return

        local_grid = robot.local_grid
        size_m = local_grid.size_meters if local_grid is not None else LOCAL_GRID_SIZE_METERS
        half_m = size_m * 0.5
        avail = max(1.0, min(w, h) - 2.0 * _VIEW_MARGIN_PX)
        scale = avail / size_m
        cx = w * 0.5
        cy = h * 0.5
        rx = robot.x
        ry = robot.y
        theta = robot.theta

        painter.save()
        painter.translate(cx, cy)
        if self._heading_up:
            # Screen +Y is down, world +Y is up; theta=90 deg is already straight up.
            painter.rotate(math.degrees(theta) - 90.0)

        # 1. Local occupancy grid image (AA off for crisp cells)
        painter.setRenderHint(QPainter.Antialiasing, False)
        if local_grid is not None:
            img = _grid_to_argb_image(local_grid.grid, _LOCAL_OCCUPIED_ARGB)
            if img is not None:
                # Position local_grid relative to the robot's current pose
                x0 = (local_grid.origin_x - rx) * scale
                y0 = -(local_grid.origin_y + local_grid.size_meters - ry) * scale
                side_px = local_grid.size_meters * scale
                painter.drawImage(QRectF(x0, y0, side_px, side_px), img)

        # 2. Faint 1.0 m grid lines relative to robot center
        self._draw_metric_grid(painter, half_m, scale)

        # 3. LiDAR rays & hit dots (AA off for speed)
        if self._show_lidar and robot.last_scan is not None:
            self._draw_lidar(painter, robot, rx, ry, scale)

        # 4. Crisp vector overlays (AA on)
        painter.setRenderHint(QPainter.Antialiasing, True)

        if self._show_safety_rings:
            self._draw_safety_rings(painter, scale)

        if self._show_dwa_path:
            self._draw_global_path(painter, robot, rx, ry, scale)
            self._draw_dwa_trajectories(painter, robot, rx, ry, scale)

        self._draw_robot(painter, robot, scale)

        painter.restore()

        # Subtle HUD label in top-left corner (screen-aligned)
        self._draw_hud(painter, size_m)

        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setPen(self._border_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0))

    def _draw_metric_grid(self, painter: QPainter, half_m: float, scale: float) -> None:
        span_px = half_m * scale
        max_step = int(math.floor(half_m))
        lines: list[QLineF] = []
        for k in range(-max_step, max_step + 1):
            if k == 0:
                continue
            offset = k * scale
            lines.append(QLineF(offset, -span_px, offset, span_px))
            lines.append(QLineF(-span_px, offset, span_px, offset))
        if lines:
            painter.setPen(self._grid_pen)
            painter.drawLines(lines)

        painter.setPen(self._grid_axis_pen)
        painter.drawLine(QLineF(0.0, -span_px, 0.0, span_px))
        painter.drawLine(QLineF(-span_px, 0.0, span_px, 0.0))

        painter.setPen(self._local_bounds_pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF(-span_px, -span_px, 2.0 * span_px, 2.0 * span_px))

    def _draw_safety_rings(self, painter: QPainter, scale: float) -> None:
        painter.setBrush(Qt.NoBrush)
        origin = QPointF(0.0, 0.0)

        r_lidar = LIDAR_MAX_RANGE * scale
        painter.setPen(self._ring_lidar_pen)
        painter.drawEllipse(origin, r_lidar, r_lidar)

        r_brake = SAFETY_BRAKE_DISTANCE * scale
        painter.setPen(self._ring_brake_pen)
        painter.drawEllipse(origin, r_brake, r_brake)

        r_dwa = DWA_CLEARANCE_MIN * scale
        painter.setPen(self._ring_dwa_pen)
        painter.drawEllipse(origin, r_dwa, r_dwa)

    def _draw_global_path(
        self,
        painter: QPainter,
        robot: OmniRobot,
        rx: float,
        ry: float,
        scale: float,
    ) -> None:
        path = robot.global_path
        if not path:
            return
        pen = (
            self._path_astar_pen
            if robot.planner_type == PlannerType.ASTAR
            else self._path_dijkstra_pen
        )
        pts = QPolygonF([QPointF((p.x - rx) * scale, -(p.y - ry) * scale) for p in path])
        painter.setBrush(Qt.NoBrush)
        painter.setPen(pen)
        painter.drawPolyline(pts)

    def _draw_dwa_trajectories(
        self,
        painter: QPainter,
        robot: OmniRobot,
        rx: float,
        ry: float,
        scale: float,
    ) -> None:
        trajs = robot.dwa_trajectories
        if not trajs:
            return
        painter.setBrush(Qt.NoBrush)

        best_admissible: QPolygonF | None = None
        best_score = -math.inf
        for traj in trajs:
            pts_arr = traj.points
            if len(pts_arr) < 2:
                continue
            poly = QPolygonF(
                [QPointF((float(p[0]) - rx) * scale, -(float(p[1]) - ry) * scale) for p in pts_arr]
            )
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

    def _draw_lidar(
        self,
        painter: QPainter,
        robot: OmniRobot,
        rx: float,
        ry: float,
        scale: float,
    ) -> None:
        scan = robot.last_scan
        if scan is None:
            return
        ox = (scan.origin_x - rx) * scale
        oy = -(scan.origin_y - ry) * scale

        normal_lines: list[QLineF] = []
        danger_lines: list[QLineF] = []
        ranges = scan.ranges
        hits = scan.hits
        endpoints = scan.endpoints
        for i in range(len(ranges)):
            ex = (float(endpoints[i, 0]) - rx) * scale
            ey = -(float(endpoints[i, 1]) - ry) * scale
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

        hit_points = scan.hit_points
        if len(hit_points) > 0:
            pts = QPolygonF(
                [
                    QPointF((float(pt[0]) - rx) * scale, -(float(pt[1]) - ry) * scale)
                    for pt in hit_points
                ]
            )
            painter.setPen(self._lidar_hit_pen)
            painter.drawPoints(pts)

    def _draw_robot(self, painter: QPainter, robot: OmniRobot, scale: float) -> None:
        radius = robot.radius if robot.radius > 0.0 else ROBOT_RADIUS
        r_px = radius * scale
        theta = robot.theta
        center = QPointF(0.0, 0.0)

        # 3 omni-wheels spaced at 120 deg in Body Frame
        wheel_dist = radius * 0.88
        half_len = max(4.0, radius * 0.42 * scale) * 0.5
        half_thick = max(2.2, radius * 0.18 * scale) * 0.5
        painter.setPen(self._wheel_pen)
        painter.setBrush(self._wheel_brush)
        for rel_angle in (math.pi / 3.0, math.pi, 5.0 * math.pi / 3.0):
            phi = theta + rel_angle
            cos_p = math.cos(phi)
            sin_p = math.sin(phi)
            wcx = wheel_dist * cos_p * scale
            wcy = -wheel_dist * sin_p * scale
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

        is_estop = (
            robot.last_safety_brake is not None
            and robot.last_safety_brake.emergency_stop
        )
        if is_estop:
            painter.setPen(self._robot_estop_pen)
            painter.setBrush(self._robot_estop_brush)
        elif robot.is_manual:
            painter.setPen(self._robot_manual_pen)
            painter.setBrush(self._robot_manual_brush)
        else:
            painter.setPen(self._robot_auto_pen)
            painter.setBrush(self._robot_auto_brush)
        painter.drawEllipse(center, r_px, r_px)

        # Body Frame axes (+X red, +Y green)
        axis_len = radius * 1.55 * scale
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        x_tip = QPointF(axis_len * cos_t, -axis_len * sin_t)
        y_tip = QPointF(-axis_len * sin_t, -axis_len * cos_t)
        _draw_arrow_pen(painter, center, x_tip, self._axis_x_pen, head_len=5.5)
        _draw_arrow_pen(painter, center, y_tip, self._axis_y_pen, head_len=5.5)

    def _draw_hud(self, painter: QPainter, size_m: float) -> None:
        orient = "Heading-Up" if self._heading_up else "World-Up"
        label = f"{orient}  |  {size_m:g}m × {size_m:g}m"
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setFont(self._font_hud)
        metrics = painter.fontMetrics()
        tw = float(metrics.horizontalAdvance(label))
        th = float(metrics.height())
        rect = QRectF(8.0, 8.0, tw + 14.0, th + 6.0)
        painter.setPen(self._hud_border_pen)
        painter.setBrush(self._hud_bg_brush)
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(self._hud_text_pen)
        painter.drawText(rect, Qt.AlignCenter, label)


class LocalMapDialog(QDialog):
    """Non-modal dialog wrapping LocalMapWidget with orientation & layer toggles."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Khung quét bản đồ Local (8m × 8m)")
        self.setModal(False)
        self.resize(440, 520)

        self._last_summary_text: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.lbl_summary = QLabel("Chưa chọn robot", self)
        self.lbl_summary.setStyleSheet(
            "QLabel { background: #F1F5F9; color: #0F172A; border: 1px solid #CBD5E1; "
            "border-radius: 4px; padding: 4px 8px; font-weight: 600; }"
        )
        root.addWidget(self.lbl_summary)

        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.combo_orientation = QComboBox(self)
        self.combo_orientation.addItem("World-Up", False)
        self.combo_orientation.addItem("Heading-Up (+X↑)", True)
        controls.addWidget(self.combo_orientation)

        self.chk_lidar = QCheckBox("LiDAR", self)
        self.chk_lidar.setChecked(True)
        controls.addWidget(self.chk_lidar)

        self.chk_dwa_path = QCheckBox("DWA && Path", self)
        self.chk_dwa_path.setChecked(True)
        controls.addWidget(self.chk_dwa_path)

        self.chk_safety_rings = QCheckBox("Safety Rings", self)
        self.chk_safety_rings.setChecked(True)
        controls.addWidget(self.chk_safety_rings)

        controls.addStretch(1)
        root.addLayout(controls)

        self.local_widget = LocalMapWidget(self)
        root.addWidget(self.local_widget, stretch=1)

        # Wire controls
        self.combo_orientation.currentIndexChanged.connect(self._on_orientation_changed)
        self.chk_lidar.toggled.connect(self.local_widget.set_show_lidar)
        self.chk_dwa_path.toggled.connect(self.local_widget.set_show_dwa_path)
        self.chk_safety_rings.toggled.connect(self.local_widget.set_show_safety_rings)

        self._last_summary_text = self.lbl_summary.text()

    def _on_orientation_changed(self, index: int) -> None:
        data = self.combo_orientation.itemData(index)
        self.local_widget.set_heading_up(bool(data))

    def set_robot(self, robot: OmniRobot | None) -> None:
        """Delegate to update_view for API consistency with LocalMapWidget."""
        self.update_view(robot)

    def update_view(self, robot: OmniRobot | None) -> None:
        """Refresh the local map widget and summary label (setText only on change)."""
        self.local_widget.set_robot(robot)
        if robot is None:
            summary = "Chưa chọn robot"
        else:
            mode = "Manual" if robot.is_manual else "Auto"
            theta_deg = math.degrees(robot.theta)
            hits = self.local_widget.hit_count
            min_r = self.local_widget.min_range
            min_txt = f"{min_r:.2f} m" if min_r is not None else "--"
            summary = (
                f"{robot.id} | {mode} | {robot.state.value} | "
                f"({robot.x:.2f}, {robot.y:.2f}, {theta_deg:.0f}°) | "
                f"Hits: {hits} | Min: {min_txt}"
            )
        if summary != self._last_summary_text:
            self._last_summary_text = summary
            self.lbl_summary.setText(summary)
