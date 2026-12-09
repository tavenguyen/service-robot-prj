# Roadmap Triển khai — `restaurant_robot_sim`

Lộ trình phát triển gồm **7 giai đoạn (Phase 0 $\rightarrow$ Phase 6)**, sắp xếp theo thứ tự phụ thuộc từ nền tảng dữ liệu đến lõi mô phỏng, giao diện và kiểm thử bảo vệ đồ án.

```mermaid
flowchart LR
    P0["Phase 0: Nền tảng & Dữ liệu"] --> P1["Phase 1: Map Editor"]
    P0 --> P2["Phase 2: Grid, LiDAR & A*/Dijkstra"]
    P2 --> P3["Phase 3: OmniRobot, DWA & Safety"]
    P3 --> P4["Phase 4: Task Scheduler & FSM"]
    P4 --> P5["Phase 5: Main Simulator UI"]
    P5 --> P6["Phase 6: Test, Benchmark & Docs"]
```

---

## Tổng quan Tiến độ

| Phase | Tên giai đoạn | Trạng thái | Tóm tắt hiện trạng |
| :--- | :--- | :--- | :--- |
| **Phase 0** | Khởi tạo & Dữ liệu chuẩn | `Done` (100%) | Hoàn thiện `config/menu.json` (26 món, 5 nhóm), `core/menu_io.py`, runtime models & enums trong `core/models.py` + **22/22 unit tests pass**. |
| **Phase 1** | Trình thiết kế Bản đồ (`map_editor.py`) | `Done` (100%) | Hoàn thiện toàn bộ tính năng vẽ/validate/JSON + **34/34 unit tests pass**. |
| **Phase 2** | Lưới, LiDAR & Quy hoạch Toàn cục | `Done` (100%) | Hoàn thiện `core/occupancy_grid.py`, `core/lidar.py`, `core/global_planners.py` + đồng bộ `map_validator.py` + **19/19 unit tests pass**. |
| **Phase 3** | Động học, Omni-DWA & An toàn | `Done` (100%) | Hoàn thiện `core/omni_robot.py`, `core/dwa_planner.py`, `core/people_sim.py` + **41/41 unit tests pass** (tổng **116/116**). |
| **Phase 4** | Điều phối Đa Robot & Nhà bếp | `Done` (100%) | Hoàn thiện `core/task_scheduler.py`, `core/customer_flow.py` (2 pha, FIFO-3 + Nearest Neighbor, 5 edge cases, Customer Flow) + **9/9 unit tests pass** (tổng **125/125**). |
| **Phase 5** | Giao diện Mô phỏng Chính (`main_sim.py`) | `Done` (100%) | Hoàn thiện `ui/sim_canvas.py`, `ui/order_dialog.py`, `ui/control_panel.py`, `main_sim.py` ($20\text{ Hz}$, 6 lớp Debug, `W/S/A/D/Q/E`) + **7/7 UI tests pass** (tổng **132/132**). |
| **Phase 6** | Kiểm thử, Benchmark & Báo cáo | `Not Started` | Chưa có tests lõi mô phỏng, số liệu benchmark và bài tutorial. |

---

## Chi tiết Từng Giai đoạn

### Phase 0: Khởi tạo & Dữ liệu chuẩn (`Done`)
* **Mục tiêu:** Chốt môi trường chạy, dữ liệu JSON mẫu và toàn bộ domain models/enums.
* **Deliverables (đã xong):**
  * [pyproject.toml](../pyproject.toml), `uv.lock`, `.venv/`
  * [config/maps/default_map.json](../config/maps/default_map.json), [config/maps/vie_restaurant.json](../config/maps/vie_restaurant.json), [config/menu.json](../config/menu.json) (26 món, 5 nhóm theo [JSON Schemas](reference/json-schemas.md))
  * [core/models.py](../core/models.py) (map models + runtime models `MenuItem`, `DishOrder`, `Person`, `CircleObstacle` & 4 enums `RobotState`, `DishStatus`, `PersonState`, `PlannerType`), [core/map_io.py](../core/map_io.py), [core/menu_io.py](../core/menu_io.py), [core/map_validator.py](../core/map_validator.py)
  * [tests/test_menu_and_runtime_models.py](../tests/test_menu_and_runtime_models.py) (**22/22 tests pass**)
* **Done Criteria:** Load thành công cả `menu.json` và `default_map.json`; các model/enum có validation và unit test.

---

### Phase 1: Trình thiết kế Bản đồ (`Done`)
* **Mục tiêu:** Xây dựng ứng dụng độc lập `map_editor.py` để thiết kế và kiểm định bản đồ nhà hàng.
* **Deliverables (đã xong):** [map_editor.py](../map_editor.py), [ui/coord_transform.py](../ui/coord_transform.py), [ui/map_editor_canvas.py](../ui/map_editor_canvas.py), `tests/test_map_*.py`.
* **Done Criteria:** Vẽ/chỉnh/xóa tường, bàn/ghế/`service_waypoint`, `parking_zone` (tính $N_{\max}$), `pickup_waypoints`, `entrances`; `Load/Export JSON` chuẩn xác; **34/34 tests pass**.

---

### Phase 2: Lưới, LiDAR & Quy hoạch Toàn cục (`Done`)
* **Mục tiêu:** Xây dựng tầng nhận thức không gian và tìm đường toàn cục trên bản đồ lưới.
* **Deliverables (đã xong):** [core/occupancy_grid.py](../core/occupancy_grid.py), [core/lidar.py](../core/lidar.py), [core/global_planners.py](../core/global_planners.py), [core/map_validator.py](../core/map_validator.py) (dùng chung `GlobalOccupancyGrid`), `tests/test_occupancy_grid.py`, `tests/test_lidar.py`, `tests/test_global_planners.py`.
* **Công việc chính (đã hoàn thành):**
  * `GlobalOccupancyGrid` ($200 \times 140$ ô, $0.1\text{m/ô}$, inflate $0.30\text{m}$, `find_nearest_free_cell`) và `LocalOccupancyGrid` ($80 \times 80$ ô, $8.0\text{m} \times 8.0\text{m}$ World Frame quanh robot).
  * `LiDAR 360°` (`Lidar2D`, `LidarScan`): 120 tia ($3^\circ$), $R_{\max} = 4.0\text{m}$, nhiễu $\mathcal{N}(0, 0.01^2)$, quét 4 lớp vật cản vật lý, xuyên vùng ảo và khách đang ngồi.
  * `A*` (Euclidean) và `Dijkstra` ($h = 0$) 8 hướng với corner-pinch guard, tự tìm free cell gần nhất làm Start Node khi robot lẹm vùng inflate, trả về `PlanResult` (`Plan Time (ms)`, `Visited Nodes`, `Path Length (m)`).
* **Done Criteria:** A* và Dijkstra tìm được đường đi hợp lệ trên `default_map.json`; A* có số node duyệt ít hơn Dijkstra (`3050` vs `17959` nodes tới Table 8, cùng `14.861m`); **19/19 tests pass** (tổng suite **75/75 tests pass**).

---

### Phase 3: Động học, Omni-DWA & An toàn (`Done`)
* **Mục tiêu:** Điều khiển robot di chuyển mượt trong không gian liên tục, né vật cản động và chống va chạm tuyệt đối.
* **Deliverables (đã xong):** [core/omni_robot.py](../core/omni_robot.py), [core/dwa_planner.py](../core/dwa_planner.py), [core/people_sim.py](../core/people_sim.py), `tests/test_omni_robot.py`, `tests/test_dwa_planner.py`, `tests/test_people_sim.py`.
* **Công việc chính (đã hoàn thành):**
  * Động học OmniRobot 3-DOF ($R = 0.25\text{m}$, $v_{\max} = 1.0\text{ m/s}$, $a_{\max} = 2.0\text{ m/s}^2$, $\omega_{\max} = 1.5\text{ rad/s}$, $\alpha_{\max} = 3.0\text{ rad/s}^2$) và chế độ Manual (`W/S/A/D/Q/E` theo Body Frame).
  * `Omni-DWA` ($\Delta t = 0.05\text{s}$, $T_{\text{predict}} = 1.2\text{s}$ / 6 bước), 4 thành phần hàm mục tiêu chuẩn hóa + Right-Hand Rule Bias + Dynamic Priority (`DELIVERING_FOOD` > `MOVING_TO_TABLE_ORDER` > khác).
  * `Hard Safety Brake` ($d_{\text{safe}} = 0.33\text{m}$): chiếu pháp tuyến lặp ở Manual (trượt dọc, không đâm xuyên), phanh đứng tức thời ở Auto khi vật cản động vào vùng $d \le 0.33\text{m}$ (chiếu pháp tuyến cho vật cản tĩnh).
  * Chuyển động Random Walk ($0.4 - 0.6\text{ m/s}$) cho `Roaming People` và helper bám đường A* + social force nhẹ ($0.5 - 0.8\text{ m/s}$) cho luồng khách hàng (`ENTERING` / `EXITING`).
* **Done Criteria:** Hai robot đi ngược chiều trong hành lang $2.0\text{m}$ tự né nhau không deadlock (`min_center_distance = 0.921m > 0.50m`); Manual không thể đi xuyên tường/bàn; Auto dừng ngay khi `PEOPLE` vào vùng $d \le 0.33\text{m}$; **41/41 tests pass** (tổng suite **116/116 tests pass**, benchmark $20\text{ Hz}$ trung bình $3.38\text{ ms/tick}$).

---

### Phase 4: Điều phối Đa Robot & Nhà bếp (`Done`)
* **Mục tiêu:** Hiện thực hóa bộ lập lịch đội robot, trạng thái bếp và toàn bộ kịch bản phục vụ 2 pha.
* **Deliverables (đã xong):** [core/task_scheduler.py](../core/task_scheduler.py), [core/customer_flow.py](../core/customer_flow.py), [tests/test_task_scheduler.py](../tests/test_task_scheduler.py).
* **Công việc chính (đã hoàn thành):**
  * Quản lý `parking_zone` (`reserved_slots`, hard cap $N_{\max}$) và `pickup_waypoints` (`reserved_waypoints`, `WAITING_PICKUP_SLOT` tự động đẩy lên `AT_PICKUP_COUNTER`).
  * State Machine 9 trạng thái cho `OmniRobot` và vòng đời 6 trạng thái cho `DishOrder`.
  * Phục vụ 2 pha: Phase 1 nhận trọn phiếu ($2.0\text{s}$), bếp nấu độc lập từng món theo `prep_time`; Phase 2 gom tối đa 3 khay theo FIFO + sắp xếp bàn bằng **Nearest Neighbor** + giao cuốn chiếu ($2.0\text{s}$/bàn).
  * Customer Group Flow 5 trạng thái (`ENTERING` $\rightarrow$ `SEATED_WAITING` $\rightarrow$ `EATING` $\rightarrow$ `EXITING` $\rightarrow$ `EXITED`), Hybrid Trigger, `Auto Customer Flow`, `Auto Random Order`, `Pause` / `Resume` / `Reset`.
  * Xử lý đủ 5 tình huống biên: cộng dồn order, bàn gọi $> 3$ món, `PEOPLE` chặn waypoint $> 2.0\text{s}$ ($\le 0.8\text{m}$ / $\le 1.2\text{m}$ tâm bàn), `- Remove Robot` re-queue, chuyển `Auto` $\leftrightarrow$ `Manual` & đổi `A*` $\leftrightarrow$ `Dijkstra` giữa chừng.
* **Done Criteria:** Chạy kịch bản headless đa robot trên `default_map.json` (3 robot, 8 món) đạt `8/8 DELIVERED` (`78.70s` mô phỏng) với `0` slot/waypoint rò rỉ; **9/9 tests pass** (tổng suite **125/125 tests pass**).

---

### Phase 5: Giao diện Mô phỏng Chính (`Done`)
* **Mục tiêu:** Kết nối tầng lõi với ứng dụng PyQt5 `main_sim.py` chạy thời gian thực $20\text{ Hz}$.
* **Deliverables (đã xong):** [ui/sim_canvas.py](../ui/sim_canvas.py), [ui/order_dialog.py](../ui/order_dialog.py), [ui/control_panel.py](../ui/control_panel.py), [main_sim.py](../main_sim.py), [tests/test_main_sim_ui.py](../tests/test_main_sim_ui.py).
* **Công việc chính (đã hoàn thành):**
  * Canvas 70% hiển thị sàn nhà hàng, robot (`ID`, khay `0/3–3/3`, trục `Body Frame`), `PEOPLE`, và 6 lớp Debug bật/tắt độc lập (`Global Grid`, `Local Occupancy Grid`, `Planned Path`, `LiDAR 360°`, `DWA Trajectories`, `Body Frame`).
  * `OrderDialog` click bàn chọn món theo 5 nhóm (`category`) hoặc `Random Order` (1-click).
  * Panel 30%: Quản lý đội robot (`+ Add` khóa tại $N_{\max}$, `- Remove` re-queue, `Auto/Manual` + `W/S/A/D/Q/E`, chọn `A*/Dijkstra` riêng từng robot, Benchmark Metrics), bảng Order 4 cột thời gian thực, điều khiển kịch bản (`Auto Customer Flow`, `Auto Random Order` + slider chu kỳ, slider `Roaming People` $0 - 15$, `Start / Pause / Reset`).
* **Done Criteria:** Chạy mượt $20\text{ Hz}$ (mặc định `R1` `A*` & `R2` `Dijkstra`), đổi `A*` $\leftrightarrow$ `Dijkstra` hoặc `Auto` $\leftrightarrow$ `Manual` giữa chừng hoạt động đúng; `Pause` đóng băng mọi bộ đếm; `Reset` khôi phục sạch trạng thái ban đầu; **7/7 UI tests pass** (tổng suite **132/132 tests pass**).

---

### Phase 6: Kiểm thử, Benchmark & Tài liệu Bảo vệ (`Not Started`)
* **Mục tiêu:** Đảm bảo độ ổn định toàn hệ thống, tổng hợp số liệu so sánh thuật toán và hoàn thiện hướng dẫn thực hành.
* **Deliverables:** `tests/test_*.py` (cho toàn bộ `core/`), `docs/tutorials/`.
* **Công việc chính:**
  * Viết unit/integration tests cho `occupancy_grid`, `lidar`, `global_planners`, `dwa_planner`, `task_scheduler`.
  * Stress-test kịch bản tải cao (tối đa $N_{\max}$ robot + $15$ `PEOPLE` + `Auto Random Order`).
  * Chốt bảng so sánh định lượng `A*` vs `Dijkstra` (`Plan Time`, `Visited Nodes`, `Distance`) và viết bài hướng dẫn chạy lần đầu trong `docs/tutorials/`.
* **Done Criteria:** Toàn bộ test suite pass, không lỗi runtime trong kịch bản stress-test, đủ số liệu minh chứng cho buổi bảo vệ đồ án.
