"""Right-side control panel widget for the restaurant robot simulator."""

from __future__ import annotations

import math

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.fleet_optimizer import FleetProfile
from core.models import ROBOT_TRAY_CAPACITY, PlannerType
from core.task_scheduler import SimPhase, TaskScheduler

SPEED_MULTIPLIERS: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 8.0)


class ControlPanel(QWidget):
    """Control panel with fleet management, debug layers, order queue, and scenario controls."""

    add_robot_requested = pyqtSignal()
    remove_robot_requested = pyqtSignal(str)
    apply_recommended_robots_requested = pyqtSignal()
    open_fleet_optimizer_requested = pyqtSignal()
    open_local_map_requested = pyqtSignal()
    active_robot_changed = pyqtSignal(str)
    manual_mode_toggled = pyqtSignal(bool)
    planner_changed = pyqtSignal(str, str)
    debug_layers_changed = pyqtSignal(dict)
    auto_customer_flow_toggled = pyqtSignal(bool)
    auto_random_order_toggled = pyqtSignal(bool)
    auto_order_interval_changed = pyqtSignal(float)
    roaming_people_changed = pyqtSignal(int)
    start_requested = pyqtSignal()
    pause_requested = pyqtSignal()
    reset_requested = pyqtSignal()
    speed_multiplier_changed = pyqtSignal(float)
    start_slam_requested = pyqtSignal()
    skip_slam_requested = pyqtSignal()
    enable_auto_scenario_requested = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing: bool = False
        self._last_orders_snapshot: list[tuple[int, str, str, str]] | None = None
        self._last_served_counts: tuple[int, int] | None = None
        self._last_slam_status_text: str | None = None
        self._init_ui()
        self._connect_signals()

    def _init_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)

        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        outer_layout.addWidget(scroll_area)

        content = QWidget(scroll_area)
        scroll_area.setWidget(content)

        main_layout = QVBoxLayout(content)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(10)

        main_layout.addWidget(self._build_fleet_group())
        main_layout.addWidget(self._build_orders_group(), stretch=1)
        main_layout.addWidget(self._build_scenario_group())

    def _build_fleet_group(self) -> QGroupBox:
        group = QGroupBox("Đội Robot, Debug & Metrics", self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        fleet_btn_row = QHBoxLayout()
        self.btn_add_robot = QPushButton("+ Add Robot", group)
        self.btn_remove_robot = QPushButton("- Remove Robot", group)
        self.lbl_capacity = QLabel("Robots: 0 / 0", group)
        fleet_btn_row.addWidget(self.btn_add_robot)
        fleet_btn_row.addWidget(self.btn_remove_robot)
        fleet_btn_row.addWidget(self.lbl_capacity)
        layout.addLayout(fleet_btn_row)

        recommend_row = QHBoxLayout()
        self.lbl_recommended_robots = QLabel("Gợi ý R*: Chưa có", group)
        self.btn_apply_recommended = QPushButton("Dùng R*", group)
        self.btn_apply_recommended.setEnabled(False)
        self.btn_find_optimal = QPushButton("Tìm R*...", group)
        recommend_row.addWidget(self.lbl_recommended_robots, stretch=1)
        recommend_row.addWidget(self.btn_apply_recommended)
        recommend_row.addWidget(self.btn_find_optimal)
        layout.addLayout(recommend_row)

        selector_form = QFormLayout()
        selector_form.setContentsMargins(0, 0, 0, 0)
        self.combo_active_robot = QComboBox(group)
        selector_form.addRow("Robot đang chọn:", self.combo_active_robot)

        self.combo_planner = QComboBox(group)
        self.combo_planner.addItem("A*", PlannerType.ASTAR.value)
        self.combo_planner.addItem("Dijkstra", PlannerType.DIJKSTRA.value)
        selector_form.addRow("Thuật toán:", self.combo_planner)
        layout.addLayout(selector_form)

        self.btn_toggle_manual = QPushButton("Chế độ: Auto", group)
        self.btn_toggle_manual.setCheckable(True)
        layout.addWidget(self.btn_toggle_manual)

        debug_label = QLabel("Lớp hiển thị Debug:", group)
        layout.addWidget(debug_label)

        self.chk_global_grid = QCheckBox("Global Grid", group)
        self.chk_local_grid = QCheckBox("Local Occupancy Grid", group)
        self.chk_planned_path = QCheckBox("Planned Path", group)
        self.chk_planned_path.setChecked(True)
        self.chk_lidar = QCheckBox("LiDAR 360°", group)
        self.chk_dwa = QCheckBox("DWA Trajectories", group)
        self.chk_body_frame = QCheckBox("Body Frame", group)
        self.chk_body_frame.setChecked(True)

        for chk in (
            self.chk_global_grid,
            self.chk_local_grid,
            self.chk_planned_path,
            self.chk_lidar,
            self.chk_dwa,
            self.chk_body_frame,
        ):
            layout.addWidget(chk)

        self.btn_open_local_map = QPushButton("Khung Local Map...", group)
        layout.addWidget(self.btn_open_local_map)

        self.lbl_robot_state = QLabel(f"State: - | Tray: 0/{ROBOT_TRAY_CAPACITY}", group)
        self.lbl_plan_time = QLabel("Plan Time: 0.0 ms", group)
        self.lbl_visited_nodes = QLabel("Visited Nodes: 0", group)
        self.lbl_distance = QLabel("Distance: 0.00 m", group)

        for lbl in (
            self.lbl_robot_state,
            self.lbl_plan_time,
            self.lbl_visited_nodes,
            self.lbl_distance,
        ):
            layout.addWidget(lbl)

        return group

    def _build_orders_group(self) -> QGroupBox:
        group = QGroupBox("Hàng đợi & Bàn chưa phục vụ", self)
        layout = QVBoxLayout(group)

        self.table_orders = QTableWidget(0, 4, group)
        self.table_orders.setHorizontalHeaderLabels(
            ["Bàn", "Danh sách món", "Trạng thái", "Robot"]
        )
        self.table_orders.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_orders.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_orders.verticalHeader().setVisible(False)

        header = self.table_orders.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)

        layout.addWidget(self.table_orders)
        return group

    def _build_scenario_group(self) -> QGroupBox:
        group = QGroupBox("Điều khiển Kịch bản", self)
        layout = QVBoxLayout(group)
        layout.setSpacing(6)

        self.post_slam_hint = QWidget(group)
        self.post_slam_hint.setObjectName("postSlamHint")
        self.post_slam_hint.setAttribute(Qt.WA_StyledBackground, True)
        self.post_slam_hint.setStyleSheet(
            "#postSlamHint {"
            "  background-color: #E8F5E9;"
            "  border: 1px solid #81C784;"
            "  border-radius: 4px;"
            "}"
            "#postSlamHint QLabel {"
            "  border: none;"
            "  background: transparent;"
            "  color: #1B5E20;"
            "}"
        )
        hint_layout = QVBoxLayout(self.post_slam_hint)
        hint_layout.setContentsMargins(8, 6, 8, 6)
        hint_layout.setSpacing(4)
        self.lbl_post_slam_hint = QLabel(
            "SLAM hoàn tất! Bật Auto Customer Flow / Auto Random Order "
            "hoặc bấm vào bàn để phục vụ.",
            self.post_slam_hint,
        )
        self.lbl_post_slam_hint.setWordWrap(True)
        hint_layout.addWidget(self.lbl_post_slam_hint)

        hint_btn_row = QHBoxLayout()
        hint_btn_row.setContentsMargins(0, 0, 0, 0)
        hint_btn_row.setSpacing(4)
        self.btn_enable_auto_scenario = QPushButton("Bật nhanh", self.post_slam_hint)
        self.btn_dismiss_slam_hint = QPushButton("✕", self.post_slam_hint)
        self.btn_dismiss_slam_hint.setFixedWidth(28)
        hint_btn_row.addWidget(self.btn_enable_auto_scenario, stretch=1)
        hint_btn_row.addWidget(self.btn_dismiss_slam_hint)
        hint_layout.addLayout(hint_btn_row)

        self.post_slam_hint.setVisible(False)
        layout.addWidget(self.post_slam_hint)

        self.chk_auto_customer_flow = QCheckBox("Auto Customer Flow", group)
        self.chk_auto_random_order = QCheckBox("Auto Random Order", group)
        layout.addWidget(self.chk_auto_customer_flow)
        layout.addWidget(self.chk_auto_random_order)

        interval_row = QHBoxLayout()
        self.lbl_order_interval = QLabel("Chu kỳ: 8s", group)
        self.slider_order_interval = QSlider(Qt.Horizontal, group)
        self.slider_order_interval.setRange(2, 21)
        self.slider_order_interval.setValue(8)
        interval_row.addWidget(self.lbl_order_interval)
        interval_row.addWidget(self.slider_order_interval)
        layout.addLayout(interval_row)

        roaming_row = QHBoxLayout()
        self.lbl_roaming_people = QLabel("Roaming People: 0", group)
        self.slider_roaming_people = QSlider(Qt.Horizontal, group)
        self.slider_roaming_people.setRange(0, 15)
        self.slider_roaming_people.setValue(0)
        roaming_row.addWidget(self.lbl_roaming_people)
        roaming_row.addWidget(self.slider_roaming_people)
        layout.addLayout(roaming_row)

        sim_btn_row = QHBoxLayout()
        self.btn_start = QPushButton("Start", group)
        self.btn_pause = QPushButton("Pause", group)
        self.btn_reset = QPushButton("Reset", group)
        sim_btn_row.addWidget(self.btn_start)
        sim_btn_row.addWidget(self.btn_pause)
        sim_btn_row.addWidget(self.btn_reset)
        layout.addLayout(sim_btn_row)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Tốc độ:", group))
        self.combo_speed = QComboBox(group)
        for mult in SPEED_MULTIPLIERS:
            self.combo_speed.addItem(f"{mult:g}x", mult)
        self.combo_speed.setCurrentIndex(1)
        speed_row.addWidget(self.combo_speed, stretch=1)
        layout.addLayout(speed_row)

        slam_btn_row = QHBoxLayout()
        self.btn_start_slam = QPushButton("Quét lại SLAM", group)
        self.btn_skip_slam = QPushButton("Bỏ qua SLAM", group)
        slam_btn_row.addWidget(self.btn_start_slam)
        slam_btn_row.addWidget(self.btn_skip_slam)
        self.lbl_slam_status = QLabel("Pha: SERVICE", group)
        layout.addLayout(slam_btn_row)
        layout.addWidget(self.lbl_slam_status)

        self.lbl_sim_time = QLabel("Sim Time: 0.0s | Running", group)
        self.lbl_served_dishes = QLabel("Đã phục vụ: 0 / 0 món", group)
        self.lbl_served_dishes.setStyleSheet("QLabel { font-weight: bold; color: #2E7D32; }")
        layout.addWidget(self.lbl_sim_time)
        layout.addWidget(self.lbl_served_dishes)

        return group

    def _connect_signals(self) -> None:
        self.btn_add_robot.clicked.connect(self._on_add_robot_clicked)
        self.btn_remove_robot.clicked.connect(self._on_remove_robot_clicked)
        self.btn_apply_recommended.clicked.connect(self._on_apply_recommended_clicked)
        self.btn_find_optimal.clicked.connect(self._on_find_optimal_clicked)
        self.combo_active_robot.currentIndexChanged.connect(self._on_active_robot_changed)
        self.btn_toggle_manual.toggled.connect(self._on_manual_toggled)
        self.combo_planner.currentIndexChanged.connect(self._on_planner_changed)

        for chk in (
            self.chk_global_grid,
            self.chk_local_grid,
            self.chk_planned_path,
            self.chk_lidar,
            self.chk_dwa,
            self.chk_body_frame,
        ):
            chk.toggled.connect(self._on_debug_layer_toggled)

        self.btn_open_local_map.clicked.connect(self._on_open_local_map_clicked)

        self.chk_auto_customer_flow.toggled.connect(self._on_auto_customer_flow_toggled)
        self.chk_auto_random_order.toggled.connect(self._on_auto_random_order_toggled)
        self.slider_order_interval.valueChanged.connect(self._on_order_interval_changed)
        self.slider_roaming_people.valueChanged.connect(self._on_roaming_people_changed)
        self.btn_start.clicked.connect(self._on_start_clicked)
        self.btn_pause.clicked.connect(self._on_pause_clicked)
        self.btn_reset.clicked.connect(self._on_reset_clicked)
        self.combo_speed.currentIndexChanged.connect(self._on_speed_changed)
        self.btn_start_slam.clicked.connect(self._on_start_slam_clicked)
        self.btn_skip_slam.clicked.connect(self._on_skip_slam_clicked)
        self.btn_enable_auto_scenario.clicked.connect(self._on_enable_auto_scenario_clicked)
        self.btn_dismiss_slam_hint.clicked.connect(self._on_dismiss_slam_hint_clicked)

    def _on_add_robot_clicked(self) -> None:
        if not self._syncing:
            self.add_robot_requested.emit()

    def _on_remove_robot_clicked(self) -> None:
        if self._syncing:
            return
        robot_id = self.selected_robot_id()
        if robot_id is not None:
            self.remove_robot_requested.emit(robot_id)

    def _on_apply_recommended_clicked(self) -> None:
        if not self._syncing:
            self.apply_recommended_robots_requested.emit()

    def _on_find_optimal_clicked(self) -> None:
        if not self._syncing:
            self.open_fleet_optimizer_requested.emit()

    def set_fleet_profile(self, profile: FleetProfile | None) -> None:
        """Display cached optimal robot count (R*) or uncached status on the panel."""
        if profile is None or profile.recommended_robots <= 0:
            self.lbl_recommended_robots.setText("Gợi ý R*: Chưa có")
            self.lbl_recommended_robots.setToolTip(
                "Bản đồ này chưa có dữ liệu R* (hoặc đã thay đổi). Bấm 'Tìm R*...' để benchmark."
            )
            self.btn_apply_recommended.setText("Dùng R*")
            self.btn_apply_recommended.setEnabled(False)
            return

        r_star = profile.recommended_robots
        self.lbl_recommended_robots.setText(f"Gợi ý: R* = {r_star} ({profile.scenario})")
        best = profile.best_candidate
        if best is not None:
            self.lbl_recommended_robots.setToolTip(
                f"Đã lưu cache (hash={profile.map_hash}, seeds={list(profile.seeds)}): "
                f"hoàn thành {best.completion_rate * 100.0:.1f}%, chờ TB {best.avg_wait_s:.1f}s, "
                f"stuck TB {best.avg_stuck:.2f}, điểm {best.score:.1f}"
            )
        self.btn_apply_recommended.setText(f"Dùng R* ({r_star})")
        self.btn_apply_recommended.setEnabled(True)

    def _on_active_robot_changed(self, _index: int) -> None:
        if self._syncing:
            return
        robot_id = self.selected_robot_id()
        if robot_id is not None:
            self.active_robot_changed.emit(robot_id)

    def _on_manual_toggled(self, checked: bool) -> None:
        self.btn_toggle_manual.setText(
            "Chế độ: Manual (W/S/A/D/Q/E)" if checked else "Chế độ: Auto"
        )
        if not self._syncing:
            self.manual_mode_toggled.emit(checked)

    def _on_planner_changed(self, _index: int) -> None:
        if self._syncing:
            return
        robot_id = self.selected_robot_id()
        planner_val = self.combo_planner.currentData()
        if robot_id is not None and isinstance(planner_val, str):
            self.planner_changed.emit(robot_id, planner_val)

    def _on_debug_layer_toggled(self, _checked: bool) -> None:
        if not self._syncing:
            self.debug_layers_changed.emit(self.debug_layer_dict())

    def _on_open_local_map_clicked(self) -> None:
        if not self._syncing:
            self.open_local_map_requested.emit()

    def show_post_slam_hint(self) -> None:
        """Show the non-blocking post-SLAM scenario guidance banner."""
        self.post_slam_hint.setVisible(True)

    def hide_post_slam_hint(self) -> None:
        """Hide the non-blocking post-SLAM scenario guidance banner."""
        self.post_slam_hint.setVisible(False)

    def _on_enable_auto_scenario_clicked(self) -> None:
        if not self._syncing:
            self.hide_post_slam_hint()
            self.enable_auto_scenario_requested.emit()

    def _on_dismiss_slam_hint_clicked(self) -> None:
        if not self._syncing:
            self.hide_post_slam_hint()

    def _on_auto_customer_flow_toggled(self, checked: bool) -> None:
        if not self._syncing:
            if checked:
                self.hide_post_slam_hint()
            self.auto_customer_flow_toggled.emit(checked)

    def _on_auto_random_order_toggled(self, checked: bool) -> None:
        if not self._syncing:
            if checked:
                self.hide_post_slam_hint()
            self.auto_random_order_toggled.emit(checked)

    def _on_order_interval_changed(self, value: int) -> None:
        self.lbl_order_interval.setText(f"Chu kỳ: {value}s")
        if not self._syncing:
            self.auto_order_interval_changed.emit(float(value))

    def _on_roaming_people_changed(self, value: int) -> None:
        self.lbl_roaming_people.setText(f"Roaming People: {value}")
        if not self._syncing:
            if value > 0:
                self.hide_post_slam_hint()
            self.roaming_people_changed.emit(value)

    def _on_start_clicked(self) -> None:
        if not self._syncing:
            self.start_requested.emit()

    def _on_pause_clicked(self) -> None:
        if not self._syncing:
            self.pause_requested.emit()

    def _on_reset_clicked(self) -> None:
        if not self._syncing:
            self.reset_requested.emit()

    def _on_speed_changed(self, _index: int) -> None:
        if self._syncing:
            return
        data = self.combo_speed.currentData()
        if data is not None:
            self.speed_multiplier_changed.emit(float(data))

    def set_speed_multiplier(self, multiplier: float) -> None:
        """Select the speed multiplier combo item matching ``multiplier`` without emitting."""
        prev_syncing = self._syncing
        self._syncing = True
        try:
            for idx in range(self.combo_speed.count()):
                data = self.combo_speed.itemData(idx)
                if isinstance(data, (int, float)) and math.isclose(
                    float(data), multiplier, abs_tol=1e-3
                ):
                    self.combo_speed.setCurrentIndex(idx)
                    break
        finally:
            self._syncing = prev_syncing

    def _on_start_slam_clicked(self) -> None:
        if not self._syncing:
            self.start_slam_requested.emit()

    def _on_skip_slam_clicked(self) -> None:
        if not self._syncing:
            self.skip_slam_requested.emit()

    def debug_layer_dict(self) -> dict[str, bool]:
        """Return a mapping of debug layer keys to their current visibility flags."""
        return {
            "global_grid": self.chk_global_grid.isChecked(),
            "local_grid": self.chk_local_grid.isChecked(),
            "planned_path": self.chk_planned_path.isChecked(),
            "lidar": self.chk_lidar.isChecked(),
            "dwa_trajectories": self.chk_dwa.isChecked(),
            "body_frame": self.chk_body_frame.isChecked(),
        }

    def selected_robot_id(self) -> str | None:
        """Return the currently selected robot ID in the active-robot combo box."""
        if self.combo_active_robot.count() == 0:
            return None
        data = self.combo_active_robot.currentData()
        if isinstance(data, str) and data:
            return data
        text = self.combo_active_robot.currentText()
        return text if text else None

    def sync_from_scheduler(
        self,
        scheduler: TaskScheduler,
        active_robot_id: str | None,
    ) -> str | None:
        """Synchronize all panel widgets from scheduler state without emitting user signals."""
        self._syncing = True
        try:
            self.lbl_capacity.setText(f"Robots: {len(scheduler.robots)} / {scheduler.n_max}")
            self.btn_add_robot.setEnabled(scheduler.can_add_robot)
            self.btn_remove_robot.setEnabled(bool(scheduler.robots))

            robot_ids = [robot.id for robot in scheduler.robots]
            existing_ids = [
                self.combo_active_robot.itemText(i)
                for i in range(self.combo_active_robot.count())
            ]
            if existing_ids != robot_ids:
                self.combo_active_robot.clear()
                for rid in robot_ids:
                    self.combo_active_robot.addItem(rid, rid)

            if active_robot_id in robot_ids:
                resolved_id: str | None = active_robot_id
            elif robot_ids:
                resolved_id = robot_ids[0]
            else:
                resolved_id = None

            if resolved_id is not None:
                self.combo_active_robot.setCurrentIndex(robot_ids.index(resolved_id))

            active_robot = scheduler.get_robot(resolved_id) if resolved_id is not None else None
            if active_robot is not None:
                self.btn_toggle_manual.setEnabled(True)
                self.btn_toggle_manual.setChecked(active_robot.is_manual)
                self.btn_toggle_manual.setText(
                    "Chế độ: Manual (W/S/A/D/Q/E)"
                    if active_robot.is_manual
                    else "Chế độ: Auto"
                )
                self.combo_planner.setEnabled(True)
                planner_idx = self.combo_planner.findData(active_robot.planner_type.value)
                if planner_idx >= 0:
                    self.combo_planner.setCurrentIndex(planner_idx)
                self.lbl_robot_state.setText(
                    f"State: {active_robot.state.value} | "
                    f"Tray: {active_robot.tray_count}/{ROBOT_TRAY_CAPACITY}"
                )
                self.lbl_plan_time.setText(f"Plan Time: {active_robot.last_plan_time_ms:.1f} ms")
                self.lbl_visited_nodes.setText(
                    f"Visited Nodes: {active_robot.last_visited_nodes}"
                )
                self.lbl_distance.setText(f"Distance: {active_robot.total_distance:.2f} m")
            else:
                self.btn_toggle_manual.setEnabled(False)
                self.btn_toggle_manual.setChecked(False)
                self.btn_toggle_manual.setText("Chế độ: Auto")
                self.combo_planner.setEnabled(False)
                self.lbl_robot_state.setText(f"State: - | Tray: 0/{ROBOT_TRAY_CAPACITY}")
                self.lbl_plan_time.setText("Plan Time: 0.0 ms")
                self.lbl_visited_nodes.setText("Visited Nodes: 0")
                self.lbl_distance.setText("Distance: 0.00 m")

            orders = scheduler.active_orders()
            snapshot = [
                (
                    order.table_id,
                    order.dish_name,
                    order.ui_status_text(),
                    order.assigned_robot_id or "-",
                )
                for order in orders
            ]
            if snapshot != self._last_orders_snapshot:
                self._last_orders_snapshot = snapshot
                self.table_orders.setRowCount(len(snapshot))
                for row, (tid, dish_name, status_text, robot_id) in enumerate(snapshot):
                    self.table_orders.setItem(row, 0, QTableWidgetItem(f"Bàn {tid}"))
                    self.table_orders.setItem(row, 1, QTableWidgetItem(dish_name))
                    self.table_orders.setItem(row, 2, QTableWidgetItem(status_text))
                    self.table_orders.setItem(row, 3, QTableWidgetItem(robot_id))

            self.chk_auto_customer_flow.setChecked(scheduler.auto_customer_flow)
            self.chk_auto_random_order.setChecked(scheduler.auto_random_order)

            interval_val = max(2, min(21, int(round(scheduler.auto_order_interval))))
            self.slider_order_interval.setValue(interval_val)
            self.lbl_order_interval.setText(f"Chu kỳ: {interval_val}s")

            roaming_count = max(0, min(15, len(scheduler.roaming_people)))
            self.slider_roaming_people.setValue(roaming_count)
            self.lbl_roaming_people.setText(f"Roaming People: {roaming_count}")

            self.btn_start.setEnabled(scheduler.is_paused)
            self.btn_pause.setEnabled(not scheduler.is_paused)
            status_text = "Paused" if scheduler.is_paused else "Running"
            self.lbl_sim_time.setText(f"Sim Time: {scheduler.sim_time:.1f}s | {status_text}")

            served_counts = (scheduler.delivered_count, len(scheduler.orders))
            if served_counts != self._last_served_counts:
                self._last_served_counts = served_counts
                self.lbl_served_dishes.setText(
                    f"Đã phục vụ: {served_counts[0]} / {served_counts[1]} món"
                )

            is_mapping = scheduler.phase == SimPhase.MAPPING
            self.btn_skip_slam.setEnabled(is_mapping)
            self.chk_auto_customer_flow.setEnabled(not is_mapping)
            self.chk_auto_random_order.setEnabled(not is_mapping)
            self.slider_order_interval.setEnabled(not is_mapping)
            self.slider_roaming_people.setEnabled(not is_mapping)

            if is_mapping and scheduler.slam_mapper is not None:
                m = scheduler.slam_mapper
                slam_text = (
                    f"Pha: MAPPING | Quét: {m.coverage_pct:.1f}% | Frontier: {m.frontier_count}"
                )
            elif scheduler.last_slam_metrics is not None:
                ms = scheduler.last_slam_metrics
                reason_map = {
                    "no_frontiers": "hết biên",
                    "timeout": "hết giờ",
                }
                reason_lbl = reason_map.get(ms.stop_reason, "")
                reason_suffix = f" ({reason_lbl})" if reason_lbl else ""
                slam_text = (
                    f"Pha: SERVICE | SLAM{reason_suffix} IoU: {ms.iou * 100:.1f}% | "
                    f"Quét: {ms.coverage_pct:.1f}%"
                )
            else:
                slam_text = "Pha: SERVICE"
            if slam_text != self._last_slam_status_text:
                self._last_slam_status_text = slam_text
                self.lbl_slam_status.setText(slam_text)

            return resolved_id
        finally:
            self._syncing = False
