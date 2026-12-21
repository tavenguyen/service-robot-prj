"""PyQt5 dialog for finding and inspecting the optimal robot fleet size (R*) per map."""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QCloseEvent, QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.fleet_optimizer import (
    DEFAULT_FLEET_PROFILES_PATH,
    DEFAULT_OPTIMIZER_DRAIN_S,
    DEFAULT_OPTIMIZER_DURATION_S,
    FleetProfile,
    compute_map_fingerprint,
    find_optimal_fleet_size,
    load_fleet_profile,
)
from core.metrics import BenchmarkResult, ScenarioPreset
from core.models import PlannerType, RestaurantMap


class _FleetOptimizerWorker(QThread):
    """Background worker thread running multi-seed fleet optimization."""

    progress_updated = pyqtSignal(int, int, str)
    finished_profile = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(
        self,
        rmap: RestaurantMap,
        *,
        map_name: str,
        menu_path: Path | str,
        scenario: str,
        seeds: tuple[int, ...],
        cache_path: Path | str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._rmap = rmap
        self._map_name = map_name
        self._menu_path = menu_path
        self._scenario = scenario
        self._seeds = seeds
        self._cache_path = cache_path
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        def _on_progress(done: int, total: int, res: BenchmarkResult) -> None:
            msg = (
                f"[{done}/{total}] R={res.n_robots}, seed={res.seed}: "
                f"giao {res.orders_delivered}/{res.orders_created}, "
                f"stuck={res.stuck_events}, chờ={res.avg_table_wait_s:.1f}s"
            )
            self.progress_updated.emit(done, total, msg)

        try:
            profile = find_optimal_fleet_size(
                self._rmap,
                map_name=self._map_name,
                menu_path=self._menu_path,
                scenario=self._scenario,
                planner=PlannerType.ASTAR,
                seeds=self._seeds,
                duration_s=DEFAULT_OPTIMIZER_DURATION_S,
                drain_s=DEFAULT_OPTIMIZER_DRAIN_S,
                enable_traffic_cost=True,
                lidar_noise=True,
                save_to_cache=True,
                cache_path=self._cache_path,
                progress_callback=_on_progress,
                cancel_check=lambda: self._cancel_requested,
            )
        except InterruptedError:
            self.cancelled.emit()
            return
        except Exception as exc:  # pragma: no cover - defensive GUI guard
            self.failed.emit(str(exc))
            return

        self.finished_profile.emit(profile)


class FleetOptimizerDialog(QDialog):
    """Modal dialog showing cached R* results and allowing multi-seed re-optimization."""

    def __init__(
        self,
        rmap: RestaurantMap,
        *,
        map_name: str,
        n_max: int,
        menu_path: Path | str = "config/menu.json",
        cache_path: Path | str = DEFAULT_FLEET_PROFILES_PATH,
        initial_profile: FleetProfile | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Tìm Số lượng Robot Tối ưu (R*)")
        self.resize(780, 480)

        self._rmap = rmap
        self._map_name = map_name
        self._n_max = n_max
        self._menu_path = menu_path
        self._cache_path = cache_path
        self._map_hash = compute_map_fingerprint(rmap)
        self._profile: FleetProfile | None = initial_profile
        self._selected_robot_count: int | None = None
        self._worker: _FleetOptimizerWorker | None = None

        self._init_ui()
        self._load_cached_for_current_scenario(use_initial=initial_profile is not None)

    @property
    def current_profile(self) -> FleetProfile | None:
        return self._profile

    def selected_robot_count(self) -> int | None:
        return self._selected_robot_count

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        self.lbl_map_info = QLabel(
            f"Bản đồ: <b>{self._map_name}</b> | Sức chứa bãi đỗ tối đa: <b>{self._n_max}</b> | "
            f"Mã băm (hash): <code>{self._map_hash}</code>",
            self,
        )
        layout.addWidget(self.lbl_map_info)

        self.lbl_cache_status = QLabel("", self)
        layout.addWidget(self.lbl_cache_status)

        controls_row = QHBoxLayout()
        controls_row.addWidget(QLabel("Kịch bản:", self))
        self.combo_scenario = QComboBox(self)
        self.combo_scenario.addItem("Bình thường (normal)", ScenarioPreset.NORMAL.value)
        self.combo_scenario.addItem("Giờ cao điểm (rush_hour)", ScenarioPreset.RUSH_HOUR.value)
        controls_row.addWidget(self.combo_scenario)

        controls_row.addWidget(QLabel("Số seed:", self))
        self.combo_seeds = QComboBox(self)
        self.combo_seeds.addItem("3 seeds (1..3 — khuyến nghị)", (1, 2, 3))
        self.combo_seeds.addItem("5 seeds (1..5 — kỹ hơn)", (1, 2, 3, 4, 5))
        controls_row.addWidget(self.combo_seeds)

        controls_row.addStretch(1)

        self.btn_run = QPushButton("Chạy tìm R*", self)
        self.btn_cancel = QPushButton("Hủy", self)
        self.btn_cancel.setEnabled(False)
        controls_row.addWidget(self.btn_run)
        controls_row.addWidget(self.btn_cancel)
        layout.addLayout(controls_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.lbl_progress = QLabel("", self)
        self.lbl_progress.setVisible(False)
        layout.addWidget(self.lbl_progress)

        self.table_results = QTableWidget(0, 8, self)
        self.table_results.setHorizontalHeaderLabels(
            [
                "Số Robot (R)",
                "Hoàn thành (%)",
                "Đơn giao TB",
                "Chờ TB (s)",
                "Stuck TB",
                "Quãng đường/đơn (m)",
                "Va chạm",
                "Điểm tổng hợp",
            ]
        )
        self.table_results.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table_results.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_results.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table_results.verticalHeader().setVisible(False)

        header = self.table_results.horizontalHeader()
        for col in range(8):
            header.setSectionResizeMode(col, QHeaderView.Stretch)
        layout.addWidget(self.table_results, stretch=1)

        footer_row = QHBoxLayout()
        self.lbl_recommendation = QLabel("", self)
        footer_row.addWidget(self.lbl_recommendation, stretch=1)

        self.btn_apply = QPushButton("Áp dụng số robot đang chọn", self)
        self.btn_apply.setEnabled(False)
        self.btn_close = QPushButton("Đóng", self)
        footer_row.addWidget(self.btn_apply)
        footer_row.addWidget(self.btn_close)
        layout.addLayout(footer_row)

        self.combo_scenario.currentIndexChanged.connect(self._on_scenario_changed)
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        self.btn_apply.clicked.connect(self._on_apply_clicked)
        self.btn_close.clicked.connect(self.reject)
        self.table_results.itemSelectionChanged.connect(self._update_apply_button_text)

    def _current_scenario(self) -> str:
        data = self.combo_scenario.currentData()
        return str(data) if data else ScenarioPreset.NORMAL.value

    def _on_scenario_changed(self, _index: int) -> None:
        self._load_cached_for_current_scenario(use_initial=False)

    def _load_cached_for_current_scenario(self, *, use_initial: bool) -> None:
        scenario = self._current_scenario()
        if (
            use_initial
            and self._profile is not None
            and self._profile.scenario == scenario
            and self._profile.map_hash == self._map_hash
        ):
            cached = self._profile
        else:
            cached = load_fleet_profile(
                self._rmap,
                scenario=scenario,
                cache_path=self._cache_path,
            )
        self._profile = cached
        self._render_profile(cached)

    def _render_profile(self, profile: FleetProfile | None) -> None:
        self.table_results.setRowCount(0)
        if profile is None:
            self.lbl_cache_status.setText(
                "<span style='color:#D84315;'>Trạng thái cache: Chưa có dữ liệu cho kịch bản này "
                "(hoặc bản đồ đã thay đổi). Bấm <b>Chạy tìm R*</b> để benchmark và lưu lại.</span>"
            )
            self.lbl_recommendation.setText("Chưa có gợi ý R*.")
            self.btn_apply.setEnabled(False)
            self.btn_apply.setText("Áp dụng số robot đang chọn")
            self.btn_run.setText("Chạy tìm R*")
            return

        self.lbl_cache_status.setText(
            f"<span style='color:#2E7D32;'>Trạng thái cache: Đã lưu (bản đồ không đổi) — "
            f"cập nhật {profile.updated_at}, seeds={list(profile.seeds)}.</span>"
        )
        self.btn_run.setText("Chạy lại R*")

        highlight_bg = QColor("#E8F5E9")
        bold_font = QFont()
        bold_font.setBold(True)
        recommended_row = -1

        self.table_results.setRowCount(len(profile.candidates))
        for row_idx, cand in enumerate(profile.candidates):
            is_best = cand.n_robots == profile.recommended_robots
            if is_best:
                recommended_row = row_idx
            r_label = f"{cand.n_robots}  (R*)" if is_best else str(cand.n_robots)
            values = [
                r_label,
                f"{cand.completion_rate * 100.0:.1f}%",
                f"{cand.avg_delivered:.1f} / {cand.avg_orders_created:.1f}",
                f"{cand.avg_wait_s:.2f}",
                f"{cand.avg_stuck:.2f}",
                f"{cand.avg_dist_per_order:.2f}",
                str(cand.total_collisions),
                f"{cand.score:.2f}",
            ]
            for col_idx, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignCenter)
                if col_idx == 0:
                    item.setData(Qt.UserRole, cand.n_robots)
                if is_best:
                    item.setFont(bold_font)
                    item.setBackground(highlight_bg)
                self.table_results.setItem(row_idx, col_idx, item)

        if recommended_row >= 0:
            self.table_results.selectRow(recommended_row)

        self.lbl_recommendation.setText(
            f"<b>Khuyến nghị: R* = {profile.recommended_robots} robot</b> "
            f"(bạn có thể chọn dòng bất kỳ hoặc tự thêm/bớt &le; {self._n_max})."
        )
        self.btn_apply.setEnabled(profile.recommended_robots > 0)
        self._update_apply_button_text()

    def _selected_row_robot_count(self) -> int | None:
        row = self.table_results.currentRow()
        if row >= 0:
            item = self.table_results.item(row, 0)
            if item is not None:
                val = item.data(Qt.UserRole)
                if isinstance(val, int):
                    return val
        if self._profile is not None and self._profile.recommended_robots > 0:
            return self._profile.recommended_robots
        return None

    def _update_apply_button_text(self) -> None:
        count = self._selected_row_robot_count()
        if count is None:
            self.btn_apply.setText("Áp dụng số robot đang chọn")
            self.btn_apply.setEnabled(False)
        else:
            self.btn_apply.setText(f"Áp dụng {count} robot")
            self.btn_apply.setEnabled(self._worker is None)

    def _set_running_state(self, running: bool) -> None:
        self.btn_run.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.combo_scenario.setEnabled(not running)
        self.combo_seeds.setEnabled(not running)
        self.btn_apply.setEnabled(not running and self._selected_row_robot_count() is not None)
        self.progress_bar.setVisible(running)
        self.lbl_progress.setVisible(running)

    def _on_run_clicked(self) -> None:
        if self._worker is not None:
            return
        if self._n_max <= 0:
            QMessageBox.warning(
                self,
                "Không có bãi đỗ hợp lệ",
                "Bản đồ hiện tại không có ô đỗ robot hợp lệ để chạy benchmark.",
            )
            return

        seeds = self.combo_seeds.currentData()
        seed_tuple = tuple(int(s) for s in seeds) if seeds else (1, 2, 3)

        self.progress_bar.setRange(0, 0)
        self.lbl_progress.setText("Đang khởi chạy benchmark đa nhân...")
        self._set_running_state(True)

        worker = _FleetOptimizerWorker(
            self._rmap,
            map_name=self._map_name,
            menu_path=self._menu_path,
            scenario=self._current_scenario(),
            seeds=seed_tuple,
            cache_path=self._cache_path,
            parent=self,
        )
        worker.progress_updated.connect(self._on_worker_progress)
        worker.finished_profile.connect(self._on_worker_finished)
        worker.cancelled.connect(self._on_worker_cancelled)
        worker.failed.connect(self._on_worker_failed)
        self._worker = worker
        worker.start()

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None:
            self.lbl_progress.setText("Đang hủy tác vụ đang chạy...")
            self.btn_cancel.setEnabled(False)
            self._worker.request_cancel()

    def _on_worker_progress(self, done: int, total: int, message: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.lbl_progress.setText(message)

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            self._worker.wait(5000)
            self._worker.deleteLater()
            self._worker = None
        self._set_running_state(False)

    def _on_worker_finished(self, profile: object) -> None:
        self._cleanup_worker()
        if isinstance(profile, FleetProfile):
            self._profile = profile
            self._render_profile(profile)

    def _on_worker_cancelled(self) -> None:
        self._cleanup_worker()
        self.lbl_progress.setText("Đã hủy chạy tìm R*.")

    def _on_worker_failed(self, err: str) -> None:
        self._cleanup_worker()
        QMessageBox.critical(self, "Lỗi khi chạy benchmark", err)

    def _on_apply_clicked(self) -> None:
        count = self._selected_row_robot_count()
        if count is not None:
            self._selected_robot_count = count
            self.accept()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(5000)
        super().closeEvent(event)
