"""PyQt5 Real-Time Restaurant Robot Simulator application."""

from __future__ import annotations

import contextlib
import sys
import time
from pathlib import Path

from PyQt5.QtCore import QEvent, QObject, Qt, QTimer
from PyQt5.QtGui import QCloseEvent, QKeyEvent, QKeySequence, QShowEvent
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QWidget,
)

from core.fleet_optimizer import (
    DEFAULT_FLEET_PROFILES_PATH,
    FleetProfile,
    load_fleet_profile,
)
from core.map_io import MapFormatError, create_default_map, load_map
from core.menu_io import MenuFormatError, load_menu
from core.models import SIM_DT, MenuItem, PlannerType, RestaurantMap
from core.omni_robot import ManualKeyInput, OmniRobot
from core.task_scheduler import SimPhase, TaskScheduler
from ui.control_panel import ControlPanel
from ui.fleet_optimizer_dialog import FleetOptimizerDialog
from ui.local_map_widget import LocalMapDialog
from ui.order_dialog import OrderDialog
from ui.sim_canvas import DebugLayerConfig, SimCanvas
from ui.slam_map_widget import SlamGlobalMapWidget

DEFAULT_MAP_PATH = Path("config/maps/default_map.json")
DEFAULT_MENU_PATH = Path("config/menu.json")
SIM_TIMER_INTERVAL_MS = 50
MAX_STEP_BUDGET_MS: float = 32.0

_MANUAL_KEYS: frozenset[int] = frozenset(
    {
        Qt.Key_W,
        Qt.Key_S,
        Qt.Key_A,
        Qt.Key_D,
        Qt.Key_Q,
        Qt.Key_E,
    }
)


class MainSimWindow(QMainWindow):
    """Main window for the real-time 2D restaurant robot simulator."""

    def __init__(
        self,
        initial_map_path: Path | str | None = None,
        menu_path: Path | str | None = None,
        *,
        auto_start: bool = True,
        fleet_profiles_path: Path | str = DEFAULT_FLEET_PROFILES_PATH,
    ) -> None:
        super().__init__()
        self.setWindowTitle("Restaurant Robot Simulator")
        self.resize(1600, 860)

        rmap, map_name = self._load_initial_map(initial_map_path)
        menu_items = self._load_initial_menu(menu_path)

        self._map_name: str = map_name
        self._menu_path: Path = Path(menu_path) if menu_path is not None else DEFAULT_MENU_PATH
        self._fleet_profiles_path: Path = Path(fleet_profiles_path)
        self._fleet_profile: FleetProfile | None = None
        self._interactive_prompts: bool = bool(auto_start)
        self._cursor_world: tuple[float, float] = (0.0, 0.0)
        self._pressed_keys: set[int] = set()
        self._app_filter_installed: bool = False
        self._initial_fit_done: bool = False
        self._speed_multiplier: float = 1.0
        self._last_steps_executed: int = 1
        self._speed_throttled: bool = False

        self.scheduler = TaskScheduler(rmap, menu_items)
        self._init_default_robots()
        self._active_robot_id: str | None = (
            self.scheduler.robots[0].id if self.scheduler.robots else None
        )
        if auto_start:
            self.scheduler.start_slam_mapping()
            if self.scheduler.slam_robot_id is not None:
                self._active_robot_id = self.scheduler.slam_robot_id

        self.canvas = SimCanvas(self.scheduler, self)
        self.slam_map_widget = SlamGlobalMapWidget(self.scheduler, self)
        self.control_panel = ControlPanel(self)
        self._local_map_dialog: LocalMapDialog | None = None

        self._init_actions()
        self._init_menus()
        self._init_central_layout()
        self._init_status_bar()
        self._connect_signals()

        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            self._app_filter_installed = True

        self._sim_running: bool = False
        self.sim_timer = QTimer(self)
        self.sim_timer.setSingleShot(True)
        self.sim_timer.timeout.connect(self.step_once)

        self._refresh_fleet_profile(prompt_if_missing=self._interactive_prompts)
        self._sync_ui()
        if auto_start:
            self._sim_running = True
            self.sim_timer.start(SIM_TIMER_INTERVAL_MS)

    # ------------------------------------------------------------------
    # Initialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_initial_map(
        initial_map_path: Path | str | None,
    ) -> tuple[RestaurantMap, str]:
        if initial_map_path is not None:
            path = Path(initial_map_path)
            return load_map(path), path.name
        if DEFAULT_MAP_PATH.exists():
            return load_map(DEFAULT_MAP_PATH), DEFAULT_MAP_PATH.name
        return create_default_map(), "Default Map"

    @staticmethod
    def _load_initial_menu(menu_path: Path | str | None) -> list[MenuItem]:
        if menu_path is not None:
            return load_menu(menu_path)
        if DEFAULT_MENU_PATH.exists():
            return load_menu(DEFAULT_MENU_PATH)
        return []

    def _init_default_robots(self) -> None:
        self.scheduler.add_robot(PlannerType.ASTAR)
        self.scheduler.add_robot(PlannerType.DIJKSTRA)

    def _init_actions(self) -> None:
        self.action_load_map = QAction("Load Map JSON...", self)
        self.action_load_map.setShortcut(QKeySequence("Ctrl+O"))
        self.action_load_map.triggered.connect(self._on_load_map_dialog)

        self.action_quit = QAction("Quit", self)
        self.action_quit.setShortcut(QKeySequence("Ctrl+Q"))
        self.action_quit.triggered.connect(self.close)

        self.action_zoom_in = QAction("Zoom In", self)
        self.action_zoom_in.triggered.connect(self.canvas.zoom_in)

        self.action_zoom_out = QAction("Zoom Out", self)
        self.action_zoom_out.triggered.connect(self.canvas.zoom_out)

        self.action_fit_map = QAction("Fit Map to View", self)
        self.action_fit_map.setShortcut(QKeySequence("Ctrl+0"))
        self.action_fit_map.triggered.connect(self.fit_map_to_view)

        self.action_reset_zoom = QAction("Reset Zoom (50 px/m)", self)
        self.action_reset_zoom.triggered.connect(self.canvas.reset_zoom)

        self.action_local_map = QAction("Local Map View", self)
        self.action_local_map.triggered.connect(self.open_local_map_dialog)

        self.action_toggle_slam_map = QAction("Hiện Bản đồ Toàn cục SLAM", self)
        self.action_toggle_slam_map.setCheckable(True)
        self.action_toggle_slam_map.setChecked(True)
        self.action_toggle_slam_map.toggled.connect(self.slam_map_widget.setVisible)

        self.action_find_optimal_robots = QAction("Tìm số robot tối ưu (R*)...", self)
        self.action_find_optimal_robots.triggered.connect(self.open_fleet_optimizer_dialog)

    def _init_menus(self) -> None:
        menu_bar = self.menuBar()
        file_menu = menu_bar.addMenu("File")
        file_menu.addAction(self.action_load_map)
        file_menu.addSeparator()
        file_menu.addAction(self.action_quit)

        view_menu = menu_bar.addMenu("View")
        view_menu.addAction(self.action_zoom_in)
        view_menu.addAction(self.action_zoom_out)
        view_menu.addAction(self.action_fit_map)
        view_menu.addAction(self.action_reset_zoom)
        view_menu.addSeparator()
        view_menu.addAction(self.action_local_map)
        view_menu.addAction(self.action_toggle_slam_map)

        tools_menu = menu_bar.addMenu("Tools")
        tools_menu.addAction(self.action_find_optimal_robots)

    def _init_central_layout(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        self.scroll_area = QScrollArea(central)
        self.scroll_area.setWidget(self.canvas)
        self.scroll_area.setWidgetResizable(False)
        self.scroll_area.setAlignment(Qt.AlignCenter)

        self.map_splitter = QSplitter(Qt.Horizontal, central)
        self.map_splitter.addWidget(self.scroll_area)
        self.map_splitter.addWidget(self.slam_map_widget)
        self.map_splitter.setStretchFactor(0, 55)
        self.map_splitter.setStretchFactor(1, 45)
        self.map_splitter.setSizes([660, 540])

        layout.addWidget(self.map_splitter, stretch=7)
        layout.addWidget(self.control_panel, stretch=3)

    def _init_status_bar(self) -> None:
        self.lbl_status_map = QLabel(self)
        self.lbl_status_cursor = QLabel(self)
        self.lbl_status_run = QLabel(self)
        self.lbl_status_speed = QLabel(self)
        self.lbl_status_manual = QLabel(self)

        bar = self.statusBar()
        bar.addWidget(self.lbl_status_map)
        bar.addWidget(self.lbl_status_cursor)
        bar.addWidget(self.lbl_status_run)
        bar.addWidget(self.lbl_status_speed)
        bar.addPermanentWidget(self.lbl_status_manual)

    def _connect_signals(self) -> None:
        self.canvas.table_clicked.connect(self.open_order_dialog)
        self.canvas.robot_clicked.connect(self._on_robot_selected)
        self.canvas.cursor_world_moved.connect(self._on_cursor_world_moved)

        self.control_panel.add_robot_requested.connect(self._on_add_robot)
        self.control_panel.remove_robot_requested.connect(self._on_remove_robot)
        self.control_panel.apply_recommended_robots_requested.connect(
            self._on_apply_recommended_robots
        )
        self.control_panel.open_fleet_optimizer_requested.connect(
            self.open_fleet_optimizer_dialog
        )
        self.control_panel.open_local_map_requested.connect(
            self.open_local_map_dialog
        )
        self.control_panel.active_robot_changed.connect(self._on_robot_selected)
        self.control_panel.manual_mode_toggled.connect(self._on_manual_mode_toggled)
        self.control_panel.planner_changed.connect(self._on_planner_changed)
        self.control_panel.debug_layers_changed.connect(self._on_debug_layers_changed)
        self.control_panel.auto_customer_flow_toggled.connect(
            self._on_auto_customer_flow_toggled
        )
        self.control_panel.auto_random_order_toggled.connect(
            self._on_auto_random_order_toggled
        )
        self.control_panel.auto_order_interval_changed.connect(
            self._on_auto_order_interval_changed
        )
        self.control_panel.roaming_people_changed.connect(self._on_roaming_people_changed)
        self.control_panel.start_requested.connect(self._on_start_requested)
        self.control_panel.pause_requested.connect(self._on_pause_requested)
        self.control_panel.reset_requested.connect(self._on_reset_requested)
        self.control_panel.start_slam_requested.connect(self._on_start_slam_requested)
        self.control_panel.skip_slam_requested.connect(self._on_skip_slam_requested)
        self.control_panel.enable_auto_scenario_requested.connect(
            self._on_enable_auto_scenario_requested
        )
        self.control_panel.speed_multiplier_changed.connect(
            self._on_speed_multiplier_changed
        )

    # ------------------------------------------------------------------
    # State & UI synchronization
    # ------------------------------------------------------------------

    def _active_robot(self) -> OmniRobot | None:
        if self._active_robot_id is None:
            return None
        return self.scheduler.get_robot(self._active_robot_id)

    def _sync_ui(self) -> None:
        self._active_robot_id = self.control_panel.sync_from_scheduler(
            self.scheduler,
            self._active_robot_id,
        )
        self.canvas.set_active_robot_id(self._active_robot_id)
        self.canvas.update()
        if self.slam_map_widget.isVisible():
            self.slam_map_widget.refresh()
        if self._local_map_dialog is not None and self._local_map_dialog.isVisible():
            self._local_map_dialog.update_view(self._active_robot())
        self._update_status_bar()

    def _update_status_bar(self) -> None:
        wx, wy = self._cursor_world
        state_text = "Paused" if self.scheduler.is_paused else "Running"
        self.lbl_status_map.setText(f"Map: {self._map_name}")
        self.lbl_status_cursor.setText(f"Cursor: ({wx:.2f}, {wy:.2f}) m")
        self.lbl_status_run.setText(f"Status: {state_text}")
        mult_str = f"{self._speed_multiplier:g}x"
        self.lbl_status_speed.setText(
            f"Speed: {mult_str} (throttled)"
            if self._speed_throttled
            else f"Speed: {mult_str}"
        )

        active_robot = self._active_robot()
        if active_robot is not None and active_robot.is_manual:
            self.lbl_status_manual.setText(
                "Manual: W/S (Fwd/Back), A/D (Strafe L/R), Q/E (Rotate CCW/CW)"
            )
        else:
            self.lbl_status_manual.setText("")

    # ------------------------------------------------------------------
    # Simulation loop & input handling
    # ------------------------------------------------------------------

    def step_once(self) -> None:
        """Advance the simulation according to the active speed multiplier and refresh UI."""
        t0 = time.perf_counter()
        manual_inputs: dict[str, ManualKeyInput] | None = None
        active_robot = self._active_robot()
        is_manual = active_robot is not None and active_robot.is_manual
        if is_manual:
            assert active_robot is not None
            manual_inputs = {
                active_robot.id: ManualKeyInput(
                    w=Qt.Key_W in self._pressed_keys,
                    s=Qt.Key_S in self._pressed_keys,
                    a=Qt.Key_A in self._pressed_keys,
                    d=Qt.Key_D in self._pressed_keys,
                    q=Qt.Key_Q in self._pressed_keys,
                    e=Qt.Key_E in self._pressed_keys,
                )
            }

        target_steps = (
            1
            if (self._speed_multiplier <= 1.0 or is_manual)
            else max(1, int(round(self._speed_multiplier)))
        )
        steps_done = 0
        throttled = False
        for idx in range(target_steps):
            if idx > 0:
                if (
                    self.scheduler.is_paused
                    or QApplication.activeModalWidget() is not None
                ):
                    break
                if (time.perf_counter() - t0) * 1000.0 >= MAX_STEP_BUDGET_MS:
                    throttled = True
                    break

            prev_phase = self.scheduler.phase
            is_last_step = idx == target_steps - 1
            self.scheduler.step(
                SIM_DT,
                manual_inputs=manual_inputs,
                debug_robot_id=(self._active_robot_id or "") if is_last_step else "",
            )
            steps_done += 1

            if (
                prev_phase == SimPhase.MAPPING
                and self.scheduler.phase == SimPhase.SERVICE
            ):
                self._speed_multiplier = 1.0
                self.control_panel.set_speed_multiplier(1.0)
                self.control_panel.show_post_slam_hint()
                self.statusBar().showMessage(
                    "SLAM xong — Hãy bật Điều khiển Kịch bản để bắt đầu phục vụ",
                    8000,
                )
                break

        self._last_steps_executed = steps_done
        self._speed_throttled = throttled
        self._sync_ui()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self._sim_running and not self.scheduler.is_paused:
            base_interval = (
                int(round(SIM_TIMER_INTERVAL_MS / self._speed_multiplier))
                if self._speed_multiplier < 1.0
                else SIM_TIMER_INTERVAL_MS
            )
            self.sim_timer.start(max(1, int(base_interval - elapsed_ms)))

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Capture W/S/A/D/Q/E keys globally when active robot is in Manual mode."""
        etype = event.type()
        if etype == QEvent.WindowDeactivate:
            self._pressed_keys.clear()
            return False

        if etype in (QEvent.KeyPress, QEvent.KeyRelease) and isinstance(event, QKeyEvent):
            if QApplication.activeModalWidget() is not None:
                return False

            active_robot = self._active_robot()
            if active_robot is None or not active_robot.is_manual:
                return False

            key = event.key()
            if key not in _MANUAL_KEYS:
                return False

            if event.isAutoRepeat():
                return True

            if etype == QEvent.KeyPress:
                self._pressed_keys.add(key)
            else:
                self._pressed_keys.discard(key)
            return True

        return super().eventFilter(obj, event)

    def fit_map_to_view(self) -> None:
        """Scale canvas so the entire map fits inside the scroll viewport."""
        vp = self.scroll_area.viewport()
        if vp.width() > 50 and vp.height() > 50:
            self.canvas.fit_to_viewport(vp.width(), vp.height())

    def showEvent(self, event: QShowEvent) -> None:
        """Auto-fit the map on first show once viewport geometry is finalized."""
        super().showEvent(event)
        if not self._initial_fit_done:
            self._initial_fit_done = True
            QTimer.singleShot(0, self.fit_map_to_view)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Stop simulation timer and remove global event filter on close."""
        self._sim_running = False
        self.sim_timer.stop()
        if self._local_map_dialog is not None:
            self._local_map_dialog.close()
        app = QApplication.instance()
        if app is not None and self._app_filter_installed:
            app.removeEventFilter(self)
            self._app_filter_installed = False
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Slots & actions
    # ------------------------------------------------------------------

    def open_local_map_dialog(self) -> None:
        """Lazily open or focus the non-modal LocalMapDialog for the active robot."""
        if self._local_map_dialog is None:
            self._local_map_dialog = LocalMapDialog(parent=self)
        self._local_map_dialog.update_view(self._active_robot())
        self._local_map_dialog.show()
        self._local_map_dialog.raise_()
        self._local_map_dialog.activateWindow()

    def open_order_dialog(self, table_id: int) -> None:
        """Open OrderDialog for table_id and enqueue selected dishes on accept."""
        if self.scheduler.phase == SimPhase.MAPPING:
            return
        existing = [
            order for order in self.scheduler.orders if order.table_id == table_id
        ]
        dlg = OrderDialog(
            table_id,
            self.scheduler.menu_items,
            existing_orders=existing,
            rng=self.scheduler.rng,
            parent=self,
        )
        if dlg.exec_() == OrderDialog.Accepted:
            items = dlg.selected_items()
            if items:
                self.scheduler.place_order(
                    table_id,
                    items,
                    spawn_customer_if_empty=True,
                )
                self.control_panel.hide_post_slam_hint()
                self._sync_ui()

    def load_map_file(self, path: Path | str) -> bool:
        """Load a RestaurantMap JSON file and reinitialize the simulation."""
        source = Path(path)
        try:
            rmap = load_map(source)
        except (OSError, MapFormatError) as exc:
            QMessageBox.warning(
                self,
                "Load Map Failed",
                f"Could not load map from {source}:\n{exc}",
            )
            return False

        self._map_name = source.name
        self._pressed_keys.clear()
        self.scheduler = TaskScheduler(rmap, self.scheduler.menu_items)
        self._init_default_robots()
        self._active_robot_id = (
            self.scheduler.robots[0].id if self.scheduler.robots else None
        )
        if self._interactive_prompts:
            self.scheduler.start_slam_mapping()
            if self.scheduler.slam_robot_id is not None:
                self._active_robot_id = self.scheduler.slam_robot_id
        self.canvas.set_scheduler(self.scheduler)
        self.slam_map_widget.set_scheduler(self.scheduler)
        self.fit_map_to_view()
        self._refresh_fleet_profile(prompt_if_missing=self._interactive_prompts)
        self._sync_ui()
        return True

    def _refresh_fleet_profile(self, *, prompt_if_missing: bool = False) -> None:
        """Check content-hashed cache for the active map and update ControlPanel."""
        self._fleet_profile = load_fleet_profile(
            self.scheduler.rmap,
            cache_path=self._fleet_profiles_path,
        )
        self.control_panel.set_fleet_profile(self._fleet_profile)
        if prompt_if_missing and self._fleet_profile is None and self.scheduler.n_max > 0:
            QTimer.singleShot(0, self._prompt_missing_fleet_profile)

    def _prompt_missing_fleet_profile(self) -> None:
        if self._fleet_profile is not None or not self.isVisible():
            return
        reply = QMessageBox.question(
            self,
            "Chưa có số robot tối ưu (R*)",
            f"Bản đồ '{self._map_name}' chưa có dữ liệu số robot tối ưu R* "
            f"(hoặc cấu trúc bản đồ đã thay đổi).\n\n"
            f"Bạn có muốn mở công cụ benchmark tìm R* và lưu lại ngay bây giờ không?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            self.open_fleet_optimizer_dialog()

    def set_robot_count(self, target_count: int) -> int:
        """Adjust fleet size to target_count clamped to [0, n_max]."""
        desired = max(0, min(int(target_count), self.scheduler.n_max))
        while len(self.scheduler.robots) < desired and self.scheduler.can_add_robot:
            robot = self.scheduler.add_robot(PlannerType.ASTAR)
            if robot is None:
                break
            if self._active_robot_id is None:
                self._active_robot_id = robot.id
        while len(self.scheduler.robots) > desired and self.scheduler.robots:
            self.scheduler.remove_robot(self.scheduler.robots[-1].id)
        self._pressed_keys.clear()
        self._sync_ui()
        return len(self.scheduler.robots)

    def _on_apply_recommended_robots(self) -> None:
        if self._fleet_profile is not None and self._fleet_profile.recommended_robots > 0:
            self.set_robot_count(self._fleet_profile.recommended_robots)

    def open_fleet_optimizer_dialog(self) -> None:
        """Open FleetOptimizerDialog; pause sim during modal dialog and apply if accepted."""
        was_running = not self.scheduler.is_paused
        if was_running:
            self.scheduler.pause()

        dlg = FleetOptimizerDialog(
            self.scheduler.rmap,
            map_name=self._map_name,
            n_max=self.scheduler.n_max,
            menu_path=self._menu_path,
            cache_path=self._fleet_profiles_path,
            initial_profile=self._fleet_profile,
            parent=self,
        )
        accepted = dlg.exec_() == FleetOptimizerDialog.Accepted

        if dlg.current_profile is not None:
            self._fleet_profile = dlg.current_profile
            self.control_panel.set_fleet_profile(self._fleet_profile)
        else:
            self._refresh_fleet_profile(prompt_if_missing=False)

        if accepted:
            chosen = dlg.selected_robot_count()
            if chosen is not None:
                self.set_robot_count(chosen)

        if was_running:
            self.scheduler.resume()
            if self._sim_running and not self.sim_timer.isActive():
                self.sim_timer.start(SIM_TIMER_INTERVAL_MS)
        self._sync_ui()

    def _on_load_map_dialog(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Restaurant Map JSON",
            str(DEFAULT_MAP_PATH.parent),
            "JSON Files (*.json)",
        )
        if file_path:
            self.load_map_file(file_path)

    def _on_cursor_world_moved(self, wx: float, wy: float) -> None:
        self._cursor_world = (wx, wy)
        self._update_status_bar()

    def _on_robot_selected(self, robot_id: str) -> None:
        self._active_robot_id = robot_id
        self._pressed_keys.clear()
        self._sync_ui()

    def _on_add_robot(self) -> None:
        robot = self.scheduler.add_robot()
        if self._active_robot_id is None and robot is not None:
            self._active_robot_id = robot.id
        self._sync_ui()

    def _on_remove_robot(self, robot_id: str) -> None:
        self.scheduler.remove_robot(robot_id)
        self._pressed_keys.clear()
        self._sync_ui()

    def _on_manual_mode_toggled(self, checked: bool) -> None:
        if self._active_robot_id is None:
            return
        self.scheduler.set_robot_manual_mode(self._active_robot_id, checked)
        self._pressed_keys.clear()
        self._sync_ui()

    def _on_planner_changed(self, robot_id: str, algo: str) -> None:
        self.scheduler.set_robot_planner(robot_id, algo)
        self._sync_ui()

    def _on_debug_layers_changed(self, layers: dict[str, bool]) -> None:
        self.canvas.set_debug_layers(DebugLayerConfig(**layers))

    def _on_auto_customer_flow_toggled(self, checked: bool) -> None:
        self.scheduler.auto_customer_flow = checked

    def _on_auto_random_order_toggled(self, checked: bool) -> None:
        self.scheduler.auto_random_order = checked

    def _on_auto_order_interval_changed(self, val: float) -> None:
        self.scheduler.auto_order_interval = val

    def _on_roaming_people_changed(self, count: int) -> None:
        self.scheduler.set_roaming_people_count(count)
        self.canvas.update()

    def _on_start_requested(self) -> None:
        self.scheduler.resume()
        self._sim_running = True
        if not self.sim_timer.isActive():
            self.sim_timer.start(SIM_TIMER_INTERVAL_MS)
        self._sync_ui()

    def _on_pause_requested(self) -> None:
        self.scheduler.pause()
        self._sim_running = False
        self.sim_timer.stop()
        self._sync_ui()

    def _on_speed_multiplier_changed(self, multiplier: float) -> None:
        self._speed_multiplier = max(0.5, min(8.0, float(multiplier)))
        self._speed_throttled = False
        self._update_status_bar()

    def _on_enable_auto_scenario_requested(self) -> None:
        self.scheduler.auto_customer_flow = True
        self.scheduler.auto_random_order = True
        if len(self.scheduler.roaming_people) == 0:
            with contextlib.suppress(RuntimeError):
                self.scheduler.set_roaming_people_count(4)
        self.control_panel.hide_post_slam_hint()
        self._sync_ui()

    def _on_reset_requested(self) -> None:
        self.scheduler.reset()
        self._pressed_keys.clear()
        self._speed_multiplier = 1.0
        self._speed_throttled = False
        self.control_panel.set_speed_multiplier(1.0)
        self.control_panel.hide_post_slam_hint()
        self._sync_ui()

    def _on_start_slam_requested(self) -> None:
        self.control_panel.hide_post_slam_hint()
        self.scheduler.start_slam_mapping()
        if self.scheduler.slam_robot_id is not None:
            self._active_robot_id = self.scheduler.slam_robot_id
        if not self.scheduler.is_paused:
            self._sim_running = True
            if not self.sim_timer.isActive():
                self.sim_timer.start(SIM_TIMER_INTERVAL_MS)
        self._sync_ui()

    def _on_skip_slam_requested(self) -> None:
        self.control_panel.hide_post_slam_hint()
        self.scheduler.skip_slam_mapping()
        self._sync_ui()


def main() -> int:
    """Launch the Restaurant Robot Simulator GUI application."""
    app = QApplication(sys.argv)
    initial_map: str | None = sys.argv[1] if len(sys.argv) > 1 else None
    try:
        window = MainSimWindow(initial_map_path=initial_map)
    except (OSError, MapFormatError, MenuFormatError) as exc:
        QMessageBox.critical(None, "Startup Error", str(exc))
        return 1
    window.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
