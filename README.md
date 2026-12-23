# `restaurant_robot_sim`

Phần mềm thiết kế bản đồ và mô phỏng đội robot 3-DOF omnidirectional phục vụ nhà hàng, viết bằng Python 3.10+ và PyQt5. Phần thuật toán và dữ liệu nằm ở `core/`, tách khỏi giao diện `ui/`. Dự án kèm 3 công cụ dòng lệnh chạy headless để đo benchmark (`benchmark.py`), chẩn đoán nguyên nhân kẹt (`diagnose.py`) và đánh giá hành vi con người (`eval_humans.py`).

Phần lý thuyết và công thức phục vụ báo cáo nằm riêng tại [docs/reference/report-theory-summary.md](docs/reference/report-theory-summary.md). Mục lục tài liệu đầy đủ xem tại [docs/README.md](docs/README.md).

## Visual Showcase

Ảnh chụp trực tiếp từ giao diện PyQt5 trên bản đồ `vie_restaurant.json`:

| Mô phỏng chính (`main_sim.py`, 8 robot, gợi ý `R* = 4`) | 6 lớp Debug trên robot đang chạy |
| :---: | :---: |
| ![Mô phỏng chính main_sim.py](docs/assets/main_sim_overview.png) | ![6 lớp debug trên main_sim.py](docs/assets/main_sim_debug_layers.png) |

| Thiết kế và kiểm tra bản đồ (`map_editor.py`) | Hộp thoại tìm số robot tối ưu (`FleetOptimizerDialog`) |
| :---: | :---: |
| ![Trình thiết kế bản đồ map_editor.py](docs/assets/map_editor_validation.png) | ![Hộp thoại tìm số robot tối ưu R*](docs/assets/fleet_optimizer_dialog.png) |

![Hộp thoại chọn món OrderDialog](docs/assets/order_dialog.png)

## Cấu trúc dự án

```text
service-robot-prj/
├── map_editor.py               # Thiết kế và kiểm tra bản đồ nhà hàng
├── main_sim.py                 # Mô phỏng thời gian thực (20 Hz)
├── benchmark.py                # Benchmark A/B headless và tìm R* (--find-optimal)
├── diagnose.py                 # Chẩn đoán nguyên nhân stuck và cổng Held-Out
├── eval_humans.py              # Đánh giá hành vi con người và tác động lên robot
├── config/
│   ├── menu.json               # Thực đơn Việt Nam (26 món, 5 nhóm)
│   ├── fleet_profiles.json     # Cache R* theo mã băm SHA-256 của bản đồ
│   └── maps/
│       ├── default_map.json    # Bản đồ mặc định (20m × 14m, 8 bàn, 12 ô đỗ)
│       └── vie_restaurant.json # Bản đồ lớn (20m × 14m, 26 bàn, 20 ô đỗ)
├── core/                       # Thuật toán điều hướng, cảm biến, FSM, đánh giá
├── ui/                         # Giao diện PyQt5
├── tests/                      # 178 bài kiểm thử (pytest)
└── docs/                       # Tài liệu kỹ thuật và ảnh minh họa
```

## Cài đặt và chạy nhanh

Dự án dùng [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường ảo (`PyQt5`, `numpy`, `pytest`, `ruff`). Yêu cầu Python 3.10 trở lên.

```powershell
# Cài đặt thư viện
uv sync

# Mở trình vẽ bản đồ
uv run python map_editor.py

# Chạy mô phỏng (bản đồ mặc định hoặc bản đồ lớn)
uv run python main_sim.py
uv run python main_sim.py config/maps/vie_restaurant.json
```

## Tạo bản đồ với `map_editor.py`

Mở `default_map.json` bằng `uv run python map_editor.py`, hoặc truyền thẳng đường dẫn một file có sẵn như `uv run python map_editor.py config/maps/vie_restaurant.json`.

Các bước vẽ một bản đồ dùng được cho mô phỏng:

1. Chọn `Wall` (phím `2`), kéo thả để vẽ tường bao quanh nhà hàng và vách khu vực bếp.
2. Chọn `Table + Chairs` (phím `3`) để đặt bàn kèm ghế và `service_waypoint`. Có sẵn 4 preset bố trí ghế (`2_tb`, `2_lr`, `4_sides`, `4_tb`). Nên để hành lang rộng từ `1.1–1.3 m` trở lên.
3. Chọn `Parking Zone` (phím `4`) để khoanh vùng bãi đỗ trong bếp. Chương trình tự tính sức chứa $N_{\max}$ theo khoảng cách ô đỗ `PARKING_SLOT_SPACING = 0.90 m` (`default_map.json` được `12` ô, `vie_restaurant.json` được `20` ô).
4. Chọn `Pickup Waypoint` (phím `5`) để đặt các điểm lấy món `P1, P2, ...` dọc mặt tiền quầy bếp.
5. Chọn `Entrance` (phím `6`) để đặt cổng vào/ra `E1, E2, ...` cho khách đi vào và thoát ra.

Trước khi lưu (`Ctrl+S`), bật `Preview Inflation 0.30m` để xem vùng phồng vật cản mà `A*`/`Dijkstra` sử dụng, và bật `Show Reachability` để kiểm tra xem bãi đỗ có thông đường tới toàn bộ bàn và điểm lấy món hay không. Bảng `Map Readiness & Validation` kiểm tra 6 tiêu chí; bấm vào từng dòng lỗi để nhảy tới vị trí cần sửa.

Phím tắt hay dùng: `1` (`Select / Move`), `7` hoặc `Del` (xóa), `Ctrl+O` (mở JSON), `Ctrl+Shift+S` (xuất JSON), `Ctrl+Z` / `Ctrl+Y` (Undo/Redo), `Ctrl + Scroll` (zoom).

## Chạy mô phỏng với `main_sim.py`

Bạn có thể mở bản đồ mặc định, truyền đường dẫn qua dòng lệnh, hoặc chọn file mới từ menu `File -> Load Map JSON...` (`Ctrl+O`).

Trên vùng canvas bên trái (chiếm 70% cửa sổ), bấm vào bàn (`T1, T2, ...`) để mở `OrderDialog` chọn món hoặc tạo nhanh bằng `Random Order`. Nhóm khách sẽ xuất hiện từ cổng `Entrance`, đi tới bàn và khi cả nhóm ngồi đủ ghế thì hệ thống mới tạo `DishOrder` và gọi robot. Bấm vào một robot (`R1, R2, ...`) để xem thông số hoặc điều khiển tay.

Bảng điều khiển bên phải (30%) có các nhóm chức năng chính:

- Quản lý đội robot bằng `+ Add Robot` và `- Remove Robot`, giới hạn bởi $N_{\max}$. Xóa robot đang giữ đơn sẽ trả đơn về hàng đợi.
- Đọc gợi ý số robot tối ưu $R^*$ từ `config/fleet_profiles.json` theo mã băm SHA-256 của bản đồ. Khi gặp bản đồ mới hoặc bản đồ vừa sửa, giao diện báo `Chưa có` và cho phép bấm `Tìm R*...` (hoặc menu `Tools -> Tìm số robot tối ưu (R*)...`). Bấm `Dùng R*` để áp dụng ngay; sau đó vẫn thêm/bớt robot tự do trong giới hạn $N_{\max}$.
- Đổi `A*` sang `Dijkstra` riêng cho từng robot để so sánh trực tiếp `Plan Time (ms)`, `Visited Nodes` và `Distance (m)`.
- Bật/tắt 6 lớp debug: `Global Grid`, `Local Occupancy Grid` (`8m × 8m`), `Planned Path`, `LiDAR 360°` (`120` tia), `DWA Trajectories`, `Body Frame` (trục `X` đỏ, `Y` xanh lá và 3 bánh omni).
- Chế độ `Manual` dùng `W/S` để tiến/lùi, `A/D` để trượt trái/phải và `Q/E` để xoay theo Body Frame, vẫn giữ lớp phanh an toàn `Hard Safety Brake` (`0.33 m`).
- Kịch bản tự động gồm `Auto Customer Flow`, `Auto Random Order`, slider chu kỳ, slider `Roaming People` (`0–15`) và 3 nút `Start`, `Pause`, `Reset`.

## Các chức năng chính

| Nhóm chức năng | Mô tả | Module |
| --- | --- | --- |
| Thiết kế và kiểm tra bản đồ | Vẽ trực quan, Undo/Redo, vùng phồng `0.30 m`, BFS reachability, 6 tiêu chí validation | `map_editor.py`, `core/map_io.py`, `core/map_validator.py` |
| Nhận thức LiDAR-only cho người | Robot chỉ né người qua `robot.last_scan` (`120` tia, nhiễu Gauss); vị trí các robot khác được chia sẻ qua Fleet Management | `core/lidar.py`, `core/occupancy_grid.py`, `core/omni_robot.py` |
| Đơn hàng gắn luồng khách | Chờ cả nhóm khách ngồi đủ ghế (`SEATED_WAITING`) mới tạo `DishOrder` và điều động robot | `core/customer_flow.py`, `core/task_scheduler.py` |
| Định tuyến có xét tắc nghẽn | Bản đồ chi phí mềm `traffic_cost` chuẩn hóa theo `res = 0.10 m`, chống cộng chồng lấp, chặn trần `0.25`/ô | `core/global_planners.py`, `core/task_scheduler.py` |
| Parking và dispatch | Xếp chỗ từ hàng sâu nhất để chừa cửa bãi đỗ; khi có đơn mới thì chọn robot thông thoáng ở hàng ngoài gần đích nhất | `core/task_scheduler.py` |
| Né đối đầu và gỡ kẹt | Right-Hand Rule theo hướng `lookahead` thay vì góc thân `theta`, tie-break ID số (`R2 < R10`), recovery dò hướng trống bằng LiDAR | `core/dwa_planner.py`, `core/task_scheduler.py` |
| Mô phỏng con người | Social Force có hysteresis chống giật, replan `A*` khi bị robot chặn, luồn khe ghế hẹp nhưng không đi vào `table.bounds` | `core/people_sim.py`, `core/customer_flow.py` |
| Tìm $R^*$ có cache SHA-256 | Tự phát hiện khi bản đồ đổi hình học, chạy sweep nhiều seed song song bằng `ProcessPoolExecutor` và lưu `config/fleet_profiles.json` | `core/fleet_optimizer.py`, `ui/fleet_optimizer_dialog.py` |

## Công cụ đánh giá và kết quả đo

Các lệnh chạy headless:

```powershell
# So sánh A* và Dijkstra (bật/tắt traffic_cost) trên cùng luồng khách tất định
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario normal --robots 8 --duration 60 --drain 80 --planners A* Dijkstra --compare-traffic-cost --seeds 1

# Tìm R* cho một bản đồ và lưu cache (thêm --force nếu muốn bỏ qua cache)
uv run python benchmark.py --find-optimal --map config/maps/vie_restaurant.json --scenario normal --seeds 1 2 3

# Phân tích profile R* và chẩn đoán nguyên nhân kẹt (stuck)
uv run python diagnose.py --profiles config/fleet_profiles.json
uv run python diagnose.py --map config/maps/vie_restaurant.json --robots 8 --seeds 1 2 3

# Kiểm chứng chống overfitting trên tập Held-Out (seeds 101..103)
uv run python diagnose.py --holdout-suite --export-json reports/holdout_baseline.json
uv run python diagnose.py --compare reports/holdout_baseline.json reports/holdout_candidate.json

# Đánh giá hành vi con người và đo chênh lệch với roaming=0
uv run python eval_humans.py --map config/maps/vie_restaurant.json --scenario rush_hour --robots 8 --seeds 1 2 3 --compare-no-roaming
```

### Benchmark `A*` và `Dijkstra` (`vie_restaurant.json`, `normal`, `R=8`, `60s + 80s`, `seed=1`, `lidar_noise=True`)

| Cấu hình | Đơn giao | Chưa xong | Chờ TB (s) | Quãng đường/đơn (m) | Stuck | Va chạm R-R / R-P | Plan (ms) | Nodes | Step (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A*, TC=ON, R=8, normal` | 10/12 | 2 | 75.04 | 35.73 | 6 | 0 / 0 | 4.72 | 1644 | 3.88 |
| `A*, TC=OFF, R=8, normal` | 5/12 | 7 | 64.75 | 67.92 | 16 | 0 / 0 | 5.47 | 1249 | 6.31 |
| `Dijkstra, TC=ON, R=8, normal` | 9/12 | 3 | 70.35 | 33.88 | 5 | 0 / 0 | 18.16 | 4362 | 5.23 |
| `Dijkstra, TC=OFF, R=8, normal` | 6/12 | 6 | 73.00 | 53.61 | 11 | 0 / 0 | 16.47 | 4310 | 5.49 |

Khi bật `TC=ON` trên `A*`, số đơn giao tăng từ `5/12` lên `10/12`, số lần `stuck` giảm từ `16` xuống `6` và quãng đường mỗi đơn giảm từ `67.92 m` xuống `35.73 m`, không xảy ra va chạm. `A*` lập kế hoạch nhanh hơn `Dijkstra` khoảng `3.8` lần (`4.72 ms` so với `18.16 ms`).

### Số lượng robot tối ưu $R^*$ đã cache (`config/fleet_profiles.json`)

| Bản đồ | Kịch bản | $N_{\max}$ | $R^*$ | Hoàn thành | Chờ TB (s) | Stuck TB | Va chạm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `default_map.json` | `normal` | 12 | 5 | 100.0% | 60.86 | 0.33 | 0 |
| `default_map.json` | `rush_hour` | 12 | 8 | 100.0% | 67.35 | 3.33 | 0 |
| `vie_restaurant.json` | `normal` | 20 | 4 | 97.3% | 74.87 | 2.33 | 0 |

### Chẩn đoán `stuck` và đánh giá con người

Trên `vie_restaurant.json` (`normal`, `R=8`, `seeds=[1, 2, 3]`), `diagnose.py` ghi nhận `BLOCKED_BY_ROBOT` chiếm `92.3%` (`24/26`) sự kiện `stuck`; `PARKING_CONGESTION` và `WAITING_PICKUP_QUEUE` đều bằng `0%`. Thời gian chờ tập trung ở khâu di chuyển và điều phối robot, trong khi thời gian nấu trung bình chỉ là `7.59 s`.

Trên `vie_restaurant.json` (`rush_hour`, `R=8`, `seeds=[1, 2, 3]`), `eval_humans.py` ghi nhận `0` lần người đi xuyên robot (`P-R intr=0`), `0` lần người đi xuyên bàn (`P-T intr=0`), độ giật hướng của khách là `0.34%` (`1.66%` khi thêm `8` roaming people), và `72.7%` tình huống người chủ động nhường khi gặp robot đang giao món.

### Hiệu năng trước và sau khi tối ưu (`vie_restaurant.json`, `16` robot, `41` người)

| Chỉ số | Trước | Sau | Thay đổi |
| :--- | :---: | :---: | :---: |
| `avg_step_ms` (400 bước cao điểm) | `23.80 ms` | `10.84 ms` | Nhanh hơn `2.2` lần |
| `p95_step_ms` | `30.87 ms` | `17.01 ms` | Nhanh hơn `1.8` lần |
| `max_step_ms` | `437.55 ms` | `121.20 ms` | Giảm `72.3%` |
| GUI `step_once + repaint` (16 robot, 8 roam) | — | `avg=12.69 ms`, `max=19.09 ms`, `over50ms=0` | Đạt đủ `20 FPS` |

## Kiểm thử và kiểm tra mã nguồn

```powershell
uv run ruff check core ui tests main_sim.py map_editor.py benchmark.py diagnose.py eval_humans.py
uv run pytest -q
```

Kết quả lần chạy gần nhất: `ruff check` sạch lỗi, `pytest` pass `178/178` bài kiểm thử.

## Tài liệu liên quan

- [docs/reference/report-theory-summary.md](docs/reference/report-theory-summary.md): tóm tắt lý thuyết, công thức và giả thiết phục vụ báo cáo.
- [docs/README.md](docs/README.md): mục lục toàn bộ tài liệu kỹ thuật theo chuẩn Diátaxis.
- [docs/explanation/architecture-overview.md](docs/explanation/architecture-overview.md): kiến trúc hệ thống và vòng lặp `20 Hz`.
- [docs/explanation/navigation-and-safety.md](docs/explanation/navigation-and-safety.md): điều hướng và cơ chế an toàn.
- [docs/reference/state-machine-and-api.md](docs/reference/state-machine-and-api.md): sơ đồ FSM của `OmniRobot` và vòng đời `DishOrder`.
