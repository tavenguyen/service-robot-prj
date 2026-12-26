# `restaurant_robot_sim`

Mô phỏng đội robot 3-DOF omnidirectional phục vụ nhà hàng (Python 3.10+, PyQt5, NumPy). Tách riêng thuật toán ở `core/` và giao diện ở `ui/`.

Tài liệu đầy đủ: [docs/README.md](docs/README.md)

## Ảnh chụp giao diện

| Mô phỏng chính (`main_sim.py`) | 6 lớp debug trên robot đang chạy |
| :---: | :---: |
| ![Mô phỏng chính main_sim.py](docs/assets/main_sim_overview.png) | ![6 lớp debug trên main_sim.py](docs/assets/main_sim_debug_layers.png) |

| Thiết kế bản đồ (`map_editor.py`) | Tìm số robot tối ưu (`R*`) |
| :---: | :---: |
| ![Trình thiết kế bản đồ map_editor.py](docs/assets/map_editor_validation.png) | ![Hộp thoại tìm số robot tối ưu R*](docs/assets/fleet_optimizer_dialog.png) |

**Pha 1: Quét bản đồ toàn cục SLAM song song với bản đồ thực tế**

![Quét bản đồ toàn cục SLAM song song với bản đồ thực tế](docs/assets/slam_dual_map_vie.png)

## Cài đặt và chạy

Cần Python 3.10+ và [`uv`](https://docs.astral.sh/uv/). Chưa có `uv` thì cài bằng lệnh sau:

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Linux / macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Cài thư viện và chạy:

```powershell
uv sync
uv run python map_editor.py
uv run python main_sim.py
uv run python main_sim.py config/maps/vie_restaurant.json
```

## Tạo bản đồ (`map_editor.py`)

1. `Wall` (`2`): vẽ tường bao và vách bếp.
2. `Table + Chairs` (`3`): đặt bàn, ghế và `service_waypoint` (`2_tb`, `2_lr`, `4_sides`, `4_tb`). Hành lang nên rộng `≥ 1.1–1.3 m`.
3. `Parking Zone` (`4`): khoanh bãi đỗ, tự tính `N_max` theo `PARKING_SLOT_SPACING = 0.90 m` (`default_map`: `12`, `vie_restaurant`: `20`).
4. `Pickup Waypoint` (`5`): đặt mốc lấy món `P1, P2, ...` trước quầy bếp.
5. `Entrance` (`6`): đặt cổng vào/ra `E1, E2, ...`.

Trước khi lưu (`Ctrl+S`), bật `Preview Inflation 0.30m`, `Show Reachability` và xem bảng `Map Readiness & Validation` (6 tiêu chí). Phím tắt khác: `1` chọn/kéo, `7`/`Del` xóa, `Ctrl+O` mở, `Ctrl+Shift+S` xuất, `Ctrl+Z`/`Ctrl+Y` hoàn tác, `Ctrl + Scroll` zoom.

## Chạy mô phỏng (`main_sim.py`)

- Mở bản đồ mặc định, truyền qua dòng lệnh, hoặc chọn từ `File -> Load Map JSON...` (`Ctrl+O`).
- Bấm vào bàn để mở `OrderDialog` (5 nhóm, 26 món Việt Nam). Khách đi từ cổng vào và ngồi đủ ghế thì hệ thống mới tạo `DishOrder` và gọi robot.
- Bấm vào robot để xem `Plan Time`, `Visited Nodes`, `Distance`, đổi riêng `A*`/`Dijkstra`, hoặc bật `Manual` (`W/S/A/D/Q/E`, vẫn có `Hard Safety Brake 0.33 m`).
- Trên panel phải: `+ Add Robot` / `- Remove Robot` (giới hạn `N_max`), gợi ý `R*` đọc từ `config/fleet_profiles.json` theo hash SHA-256 của bản đồ (`Dùng R*`, `Tìm R*...` hoặc menu `Tools`), 6 lớp debug (`Global Grid`, `Local Grid 8m×8m`, `Planned Path`, `LiDAR 360°`, `DWA Trajectories`, `Body Frame`), `Auto Customer Flow`, `Auto Random Order` và slider `Roaming People` (`0–15`).

![Hộp thoại chọn món OrderDialog](docs/assets/order_dialog.png)

## Điểm kỹ thuật chính

- Robot chỉ né người từ `robot.last_scan` (`120` tia, tầm `4.0 m`, nhiễu Gauss `σ = 0.01 m`); tọa độ các robot khác chia sẻ qua Fleet Management.
- Định tuyến `A*`/`Dijkstra` cộng `traffic_cost` chuẩn hóa theo `res = 0.10 m` (chặn trần `0.25`/ô, xóa trong `0.8 m` quanh start/goal).
- Parking xếp hàng sâu trước để chừa cửa bãi; dispatch chọn robot thông thoáng (không `start_snapped`) ở hàng ngoài gần đích nhất.
- `Omni-DWA` né đối đầu theo vector bên phải của hướng `lookahead`, tie-break ID số (`R2 < R10`); gỡ kẹt bằng LiDAR khi quá tiến độ.
- Người đi bộ dùng Social Force có hysteresis, tự replan `A*` khi bị robot chặn, luồn khe ghế hẹp nhưng giữ cứng biên bàn `table.bounds`.
- Tối ưu hiệu năng bằng `StaticObstacleIndex` (`pad = 0.40 m`), range culling LiDAR `4.0 m`, AABB culling DWA (`float64`), lưới `bytes` phẳng cho `A*`/`Dijkstra` và `_active_orders`.

## Benchmark và kết quả đo

```powershell
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario normal --robots 8 --duration 60 --drain 80 --planners A* Dijkstra --compare-traffic-cost --seeds 1
uv run python benchmark.py --find-optimal --map config/maps/vie_restaurant.json --scenario normal --seeds 1 2 3
uv run python diagnose.py --profiles config/fleet_profiles.json
uv run python diagnose.py --holdout-suite --export-json reports/holdout_baseline.json
uv run python diagnose.py --compare reports/holdout_baseline.json reports/holdout_candidate.json
uv run python eval_humans.py --map config/maps/vie_restaurant.json --scenario rush_hour --robots 8 --seeds 1 2 3 --compare-no-roaming
```

`vie_restaurant.json`, `normal`, `R=8`, `60s + 80s`, `seed=1`, `lidar_noise=True`:

| Cấu hình | Đơn giao | Chưa xong | Chờ TB (s) | Quãng đường/đơn (m) | Stuck | Va chạm R-R / R-P | Plan (ms) | Nodes | Step (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A*, TC=ON` | 10/12 | 2 | 75.04 | 35.73 | 6 | 0 / 0 | 4.72 | 1644 | 3.88 |
| `A*, TC=OFF` | 5/12 | 7 | 64.75 | 67.92 | 16 | 0 / 0 | 5.47 | 1249 | 6.31 |
| `Dijkstra, TC=ON` | 9/12 | 3 | 70.35 | 33.88 | 5 | 0 / 0 | 18.16 | 4362 | 5.23 |
| `Dijkstra, TC=OFF` | 6/12 | 6 | 73.00 | 53.61 | 11 | 0 / 0 | 16.47 | 4310 | 5.49 |

Profile `R*` đã cache (`config/fleet_profiles.json`, `A*`, `TC=ON`, `seeds=[1, 2, 3]`):

| Bản đồ | Kịch bản | `N_max` | `R*` | Hoàn thành | Chờ TB (s) | Stuck TB | Va chạm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `default_map.json` | `normal` | 12 | 5 | 100.0% | 60.86 | 0.33 | 0 |
| `default_map.json` | `rush_hour` | 12 | 8 | 100.0% | 67.35 | 3.33 | 0 |
| `vie_restaurant.json` | `normal` | 20 | 4 | 97.3% | 74.87 | 2.33 | 0 |

Hiệu năng trước và sau tối ưu (`vie_restaurant.json`, `16` robot, `41` người, `400` bước):

| Chỉ số | Trước | Sau |
| :--- | :---: | :---: |
| `avg_step_ms` | `23.80 ms` | `10.84 ms` |
| `p95_step_ms` | `30.87 ms` | `17.01 ms` |
| `max_step_ms` | `437.55 ms` | `121.20 ms` |
| GUI `step_once + repaint` | Chưa đo | `avg=12.69 ms`, `max=19.09 ms`, `over50ms=0` |

Chẩn đoán trên `vie_restaurant.json` (`R=8`, `seeds=[1, 2, 3]`): `92.3%` (`24/26`) sự kiện `stuck` ở kịch bản `normal` là `BLOCKED_BY_ROBOT` (`PARKING_CONGESTION` và `WAITING_PICKUP_QUEUE` đều `0%`). Ở `rush_hour`, `eval_humans.py` đo được `0` lần người đi xuyên robot hay bàn, độ giật hướng của khách `0.34%` (`1.66%` khi có `8` roaming people) và `72.7%` tình huống người nhường khi gặp robot đang giao món.

## Cấu trúc thư mục

```text
map_editor.py, main_sim.py     # Ứng dụng PyQt5
benchmark.py, diagnose.py, eval_humans.py
config/                        # menu.json, fleet_profiles.json, maps/
core/                          # Thuật toán, cảm biến, FSM, đánh giá
ui/                            # Canvas và hộp thoại PyQt5
tests/                         # 178 bài kiểm thử pytest
docs/                          # Tài liệu Diátaxis và ảnh minh họa
```

## Kiểm thử

```powershell
uv run ruff check core ui tests main_sim.py map_editor.py benchmark.py diagnose.py eval_humans.py
uv run pytest -q
```
