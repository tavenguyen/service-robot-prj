"""Side-by-side Global SLAM Occupancy Map widget for restaurant_robot_sim."""

from __future__ import annotations

import math

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QBrush, QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

from core.models import DEFAULT_MAP_HEIGHT, DEFAULT_MAP_WIDTH
from core.task_scheduler import SimPhase, TaskScheduler
from ui.sim_canvas import _slam_grid_to_argb_image

_MAP_MARGIN_PX = 14.0
_ROBOT_COLORS = (
    QColor("#1E88E5"),
    QColor("#FB8C00"),
    QColor("#43A047"),
    QColor("#8E24AA"),
    QColor("#00ACC1"),
    QColor("#E53935"),
)


class _SlamMapCanvas(QWidget):
    """Internal paint surface that auto-fits the global SLAM state grid."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scheduler: TaskScheduler | None = None
        self.setMinimumSize(240, 180)

        self._pen_border = QPen(QColor("#455A64"), 1.2)
        self._pen_frontier = QPen(QColor("#004D40"), 1.0)
        self._brush_frontier = QBrush(QColor("#00BFA5"))
        self._pen_path = QPen(
            QColor("#1E88E5"), 2.2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin
        )
        self._pen_heading = QPen(QColor("#FFFFFF"), 1.8, Qt.SolidLine, Qt.RoundCap)
        self._pen_robot_outline = QPen(QColor("#102027"), 1.2)
        self._font_placeholder = QFont("Segoe UI", 10)
        self._font_robot_id = QFont("Segoe UI", 7, QFont.Bold)
        self._color_placeholder = QColor("#607D8B")
        self._color_bg = QColor("#F8FAFC")
        self._color_unknown = QColor("#CFD8DC")
        self._color_label = QColor("#1E293B")

    def set_scheduler(self, scheduler: TaskScheduler | None) -> None:
        """Bind a TaskScheduler instance and schedule a repaint."""
        self._scheduler = scheduler
        self.update()

    def _fit_transform(
        self, map_w: float, map_h: float
    ) -> tuple[float, float, float, float]:
        """Return (origin_x_px, origin_y_px, scale_px_per_m, map_h) fitting inside widget."""
        avail_w = max(1.0, float(self.width()) - 2.0 * _MAP_MARGIN_PX)
        avail_h = max(1.0, float(self.height()) - 2.0 * _MAP_MARGIN_PX)
        safe_w = max(1e-3, map_w)
        safe_h = max(1e-3, map_h)
        scale = min(avail_w / safe_w, avail_h / safe_h)
        draw_w = safe_w * scale
        draw_h = safe_h * scale
        ox = (float(self.width()) - draw_w) * 0.5
        oy = (float(self.height()) - draw_h) * 0.5
        return ox, oy, scale, safe_h

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.fillRect(self.rect(), self._color_bg)

        scheduler = self._scheduler
        mapper = scheduler.slam_mapper if scheduler is not None else None
        if scheduler is None or mapper is None:
            painter.setRenderHint(QPainter.Antialiasing, True)
            painter.setFont(self._font_placeholder)
            painter.setPen(self._color_placeholder)
            painter.drawText(
                self.rect(),
                Qt.AlignCenter | Qt.TextWordWrap,
                "Chưa có bản đồ SLAM (đang dùng map sẵn)",
            )
            painter.end()
            return

        rmap = scheduler.rmap
        map_w = rmap.width if rmap is not None else DEFAULT_MAP_WIDTH
        map_h = rmap.height if rmap is not None else DEFAULT_MAP_HEIGHT
        ox, oy, scale, mh = self._fit_transform(map_w, map_h)
        floor_rect = QRectF(ox, oy, map_w * scale, map_h * scale)

        # Background unknown fill + crisp occupancy image (AA OFF)
        painter.fillRect(floor_rect, self._color_unknown)
        slam_img = _slam_grid_to_argb_image(mapper.state_grid)
        if slam_img is not None:
            painter.drawImage(floor_rect, slam_img)

        painter.setPen(self._pen_border)
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(floor_rect)

        painter.setRenderHint(QPainter.Antialiasing, True)

        if scheduler.phase == SimPhase.MAPPING:
            # Frontier centroids (teal dots)
            painter.setPen(self._pen_frontier)
            painter.setBrush(self._brush_frontier)
            for pt in mapper.frontier_points:
                sx = ox + pt.x * scale
                sy = oy + (mh - pt.y) * scale
                painter.drawEllipse(QPointF(sx, sy), 3.6, 3.6)

            explorer = (
                scheduler.get_robot(scheduler.slam_robot_id)
                if scheduler.slam_robot_id is not None
                else None
            )
            if explorer is not None:
                # Explorer planned path (blue)
                if explorer.global_path:
                    pts = [
                        QPointF(ox + p.x * scale, oy + (mh - p.y) * scale)
                        for p in explorer.global_path
                    ]
                    painter.setPen(self._pen_path)
                    painter.setBrush(Qt.NoBrush)
                    painter.drawPolyline(QPolygonF(pts))

                # Explorer robot circle + heading indicator
                cx = ox + explorer.x * scale
                cy = oy + (mh - explorer.y) * scale
                r_px = max(4.5, explorer.radius * scale)
                painter.setPen(self._pen_robot_outline)
                painter.setBrush(QBrush(QColor("#1E88E5")))
                painter.drawEllipse(QPointF(cx, cy), r_px, r_px)

                hx = cx + math.cos(explorer.theta) * r_px * 1.1
                hy = cy - math.sin(explorer.theta) * r_px * 1.1
                painter.setPen(self._pen_heading)
                painter.drawLine(QPointF(cx, cy), QPointF(hx, hy))
        else:
            # SERVICE phase: keep finished global SLAM map + live robot circles & IDs
            painter.setFont(self._font_robot_id)
            for idx, robot in enumerate(scheduler.robots):
                cx = ox + robot.x * scale
                cy = oy + (mh - robot.y) * scale
                r_px = max(4.0, robot.radius * scale)
                color = _ROBOT_COLORS[idx % len(_ROBOT_COLORS)]
                painter.setPen(self._pen_robot_outline)
                painter.setBrush(QBrush(color))
                painter.drawEllipse(QPointF(cx, cy), r_px, r_px)

                painter.setPen(self._color_label)
                painter.drawText(
                    QRectF(cx - 18.0, cy + r_px + 1.0, 36.0, 12.0),
                    Qt.AlignHCenter | Qt.AlignTop,
                    robot.id,
                )

        painter.end()


class SlamGlobalMapWidget(QWidget):
    """Side-by-side widget displaying the global SLAM occupancy map and status header."""

    def __init__(
        self,
        scheduler: TaskScheduler | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._scheduler: TaskScheduler | None = scheduler
        self._last_header_text: str | None = None

        self.setStyleSheet("SlamGlobalMapWidget { background-color: #F8FAFC; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._header_label = QLabel("Bản đồ Toàn cục SLAM", self)
        self._header_label.setAlignment(Qt.AlignCenter)
        self._header_label.setFixedHeight(28)
        self._header_label.setStyleSheet(
            "QLabel {"
            "  background-color: #F1F5F9;"
            "  color: #1E293B;"
            "  font-weight: bold;"
            "  font-size: 9pt;"
            "  border-bottom: 1px solid #CBD5E1;"
            "  padding: 2px 8px;"
            "}"
        )
        layout.addWidget(self._header_label)

        self._canvas = _SlamMapCanvas(self)
        self._canvas.set_scheduler(scheduler)
        layout.addWidget(self._canvas, stretch=1)

        self.refresh()

    @property
    def header_text(self) -> str:
        """Return the current header status text."""
        return self._header_label.text()

    def set_scheduler(self, scheduler: TaskScheduler | None) -> None:
        """Attach a new TaskScheduler and refresh both header and map canvas."""
        self._scheduler = scheduler
        self._canvas.set_scheduler(scheduler)
        self.refresh()

    def _compute_header_text(self) -> str:
        scheduler = self._scheduler
        if scheduler is None:
            return "Bản đồ Toàn cục SLAM"
        if scheduler.phase == SimPhase.MAPPING and scheduler.slam_mapper is not None:
            mapper = scheduler.slam_mapper
            return (
                f"Bản đồ Toàn cục SLAM | Đang quét: {mapper.coverage_pct:.1f}% | "
                f"Frontier: {mapper.frontier_count}"
            )
        if scheduler.last_slam_metrics is not None:
            metrics = scheduler.last_slam_metrics
            reason_map = {
                "no_frontiers": "hết biên",
                "timeout": "hết giờ",
            }
            reason_lbl = reason_map.get(metrics.stop_reason, "")
            reason_suffix = f" ({reason_lbl})" if reason_lbl else ""
            return (
                f"Bản đồ Toàn cục SLAM{reason_suffix} | Quét: {metrics.coverage_pct:.1f}% | "
                f"IoU: {metrics.iou * 100.0:.1f}%"
            )
        return "Bản đồ Toàn cục SLAM"

    def refresh(self) -> None:
        """Update header text from scheduler state and repaint the SLAM map canvas."""
        text = self._compute_header_text()
        if text != self._last_header_text:
            self._last_header_text = text
            self._header_label.setText(text)
        self._canvas.update()
