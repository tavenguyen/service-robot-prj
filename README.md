# `restaurant_robot_sim` — Mô phỏng Đa Robot Phục vụ Nhà hàng

Công cụ vẽ bản đồ và mô phỏng đội robot phục vụ nhà hàng viết bằng Python 3.10+ và PyQt5. Phần thuật toán/dữ liệu nằm ở `core/`, tách khỏi giao diện ở `ui/`.

Tài liệu kỹ thuật chi tiết xem tại [docs/README.md](docs/README.md).

---

## 1. Cài đặt môi trường

Dự án dùng [`uv`](https://docs.astral.sh/uv/) để quản lý virtual environment và các thư viện (`PyQt5`, `numpy`, `pytest`, `ruff`):

```powershell
uv sync
```

---

## 2. Cấu trúc thư mục dữ liệu (`config/`)

Thư mục `config/` tách riêng thực đơn và các file bản đồ:

```text
config/
├── menu.json                   # Thực đơn nhà hàng Việt Nam (26 món, 5 nhóm)
├── fleet_profiles.json         # Cache số lượng robot tối ưu (R*) theo mã băm SHA-256 của bản đồ
└── maps/                       # Thư mục chứa toàn bộ file bản đồ (.json)
    ├── default_map.json        # Bản đồ mặc định (20m x 14m, 8 bàn, 12 ô đỗ)
    └── vie_restaurant.json     # Bản đồ nhà hàng mẫu lớn (20m x 14m, 26 bàn, 20 ô đỗ)
```

---

## 3. Trình thiết kế bản đồ (`map_editor.py`)

Mở trình thiết kế với bản đồ mặc định (`config/maps/default_map.json`):

```powershell
uv run python map_editor.py
```

Hoặc truyền thẳng đường dẫn một bản đồ có sẵn (ví dụ `vie_restaurant.json`):

```powershell
uv run python map_editor.py config/maps/vie_restaurant.json
```

### Công cụ và phím tắt trên `map_editor.py`

Nhóm công cụ vẽ (phím `1`–`7`):
* `1` (`Select / Move`): chọn và kéo chỉnh tường, bàn, `service_waypoint`, `parking_zone`, `pickup_waypoint`, `entrance`.
* `2` (`Wall`): kéo thả vẽ tường.
* `3` (`Table + Chairs`): đặt bàn kèm ghế và `service_waypoint` theo preset.
* `4` (`Parking Zone`): khoanh vùng bãi đỗ bếp; hệ thống tự tính sức chứa tối đa $N_{\max}$ ($\ge 0.65\text{ m}$).
* `5` (`Pickup Waypoint`): đặt điểm lấy món dọc quầy bếp.
* `6` (`Entrance`): kéo thả vùng cổng vào/ra (`E1, E2...`) cho luồng khách.
* `7` / `Del`: xóa đối tượng đang chọn.

Kiểm tra bản đồ:
* `Preview Inflation 0.30m`: bật vùng phồng vật cản tĩnh dùng cho A*/Dijkstra.
* `Show Reachability`: tô vùng đi tới được từ `Parking Zone` bằng BFS 8 hướng.
* Bảng `Map Readiness & Validation`: kiểm tra 6 tiêu chí sẵn sàng, cảnh báo các edge case và cho phép bấm vào từng lỗi để nhảy tới vị trí đối tượng trên canvas.

Thao tác nhanh: `Ctrl+O` (Load JSON), `Ctrl+S` (Save), `Ctrl+Shift+S` (Export JSON), `Ctrl+Z` / `Ctrl+Y` (Undo/Redo), `Ctrl + Scroll` (Zoom).

---

## 4. Phần mềm mô phỏng chính (`main_sim.py`)

### Khởi chạy và nạp bản đồ

Chạy với bản đồ mặc định (`config/maps/default_map.json`):

```powershell
uv run python main_sim.py
```

Chạy trực tiếp với một bản đồ có sẵn qua dòng lệnh (ví dụ `vie_restaurant.json`):

```powershell
uv run python main_sim.py config/maps/vie_restaurant.json
```

Bạn cũng có thể nạp bản đồ ngay trong giao diện qua menu `File -> Load Map JSON...` (phím `Ctrl+O`), rồi chọn file `.json` bất kỳ trong `config/maps/` hoặc bản đồ tự vẽ từ `map_editor.py`.

### Sử dụng `main_sim.py`

1. Đặt món và chọn robot trên canvas bên trái (chiếm 70% cửa sổ):
   * Bấm vào bàn bất kỳ (`T1`, `T2`, ...) để mở `OrderDialog` chọn món theo 5 nhóm, hoặc bấm `Random Order` để tạo nhanh một đơn. Hệ thống sẽ spawn nhóm khách từ cổng `Entrance` đi tới bàn (Hybrid Trigger).
   * Bấm vào robot (`R1`, `R2`, ...) để chọn làm `active_robot` khi cần xem thông số hoặc lái tay.
2. Bật/tắt độc lập 6 lớp debug: `Global Grid`, `Local Occupancy Grid` ($8\text{m} \times 8\text{m}$), `Planned Path`, `LiDAR 360°` ($120$ tia), `DWA Trajectories`, `Body Frame` (trục `X` đỏ / `Y` xanh lá và 3 bánh xe omni).
3. Quản lý đội robot và đối chiếu thuật toán ở panel bên phải (30% cửa sổ):
   * `+ Add Robot` (giới hạn theo sức chứa $N_{\max}$ của `parking_zone`) và `- Remove Robot` (trả đơn đang nhận về hàng đợi).
   * Gợi ý số robot tối ưu $R^*$ tự động từ cache `config/fleet_profiles.json` (tự nhận diện khi bản đồ thay đổi qua mã băm SHA-256), kèm nút `Dùng R*` và `Tìm R*...` (hoặc menu `Tools -> Tìm số robot tối ưu (R*)...`). Người dùng vẫn toàn quyền tự thêm/bớt robot tùy ý $\le N_{\max}$.
   * Chuyển `A*` $\leftrightarrow$ `Dijkstra` riêng cho từng robot để so sánh `Plan Time (ms)`, `Visited Nodes` và `Distance (m)`.
   * Chế độ `Manual` dùng `W/S` để tiến/lùi, `A/D` để trượt trái/phải, `Q/E` để xoay theo Body Frame, kèm lớp chặn va chạm `Hard Safety Brake` ($d_{\text{safe}} = 0.33\text{ m}$).
4. Điều khiển kịch bản mô phỏng: `Auto Customer Flow`, `Auto Random Order` kèm slider chu kỳ, slider `Roaming People` ($0 - 15$) và các nút `Start` / `Pause` / `Reset`.

---

## 5. Benchmark và đánh giá thuật toán (`benchmark.py`)

Công cụ benchmark chạy headless (không cần giao diện PyQt5) với luồng khách hàng tất định dùng chung giữa các thuật toán để so sánh công bằng `A*` vs `Dijkstra` và ablation bản đồ chi phí tắc nghẽn (`TC=ON` / `TC=OFF`).

### Cách chạy

So sánh nhanh trên `vie_restaurant.json` (kịch bản `normal`, 8 robot, pha tạo đơn `60s` + pha rút đơn `80s`, có nhiễu LiDAR):

```powershell
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario normal --robots 8 --duration 60 --drain 80 --planners A* Dijkstra --compare-traffic-cost --seeds 1
```

Chạy kịch bản giờ cao điểm (`rush_hour`) với nhiều seed và xuất báo cáo CSV/JSON:

```powershell
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario rush_hour --robots 12 --duration 120 --drain 120 --planners A* Dijkstra --compare-traffic-cost --seeds 1 2 3 --export-csv results.csv --export-json results.json
```

Tìm số lượng robot tối ưu $R^*$ cho một bản đồ và lưu cache (tự bỏ qua chạy lại nếu bản đồ không đổi; thêm `--force` để ép chạy lại):

```powershell
uv run python benchmark.py --find-optimal --map config/maps/vie_restaurant.json --scenario normal --seeds 1 2 3
```

### Kết quả chạy mẫu (`vie_restaurant.json`, `normal`, 8 robot, `60s + 80s`, `seed=1`, `lidar_noise=True`)

| Cấu hình | Đơn giao | Chưa xong | Chờ TB (s) | Quãng đường / đơn (m) | Stuck | Va chạm R-R / R-P | Plan (ms) | Nodes | Step (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A*, TC=ON, R=8, normal` | **8/12** | **4** | **74.02** | **39.60** | 11 | 0 / 0 | 6.59 | **1409** | 5.93 |
| `A*, TC=OFF, R=8, normal` | 5/12 | 7 | 81.00 | 60.30 | 10 | 0 / 0 | 6.28 | 1468 | 5.05 |
| `Dijkstra, TC=ON, R=8, normal` | **9/12** | **3** | **70.35** | **33.88** | **5** | 0 / 0 | 18.16 | 4362 | 5.23 |
| `Dijkstra, TC=OFF, R=8, normal` | 6/12 | 6 | 73.00 | 53.61 | 11 | 0 / 0 | 16.47 | 4310 | 5.49 |

Ghi chú: `TC=ON` / `TC=OFF` lần lượt là bật / tắt `traffic_cost` (chi phí mềm đã chuẩn hóa theo kích thước ô lưới `res=0.10 m`, chống cộng chồng lấp và chặn trần `0.25`/ô).

* **An toàn & tốc độ thời gian thực:** không xảy ra va chạm (`0 / 0`) trên tất cả cấu hình; tốc độ mô phỏng trung bình `~5.2–5.9 ms/step` (thấp hơn nhiều so với ngân sách real-time `50 ms/step`).
* **Hiệu quả của `traffic_cost` đã chuẩn hóa:** trên cả `A*` và `Dijkstra`, `TC=ON` đều **giao nhiều hơn +3 đơn** (`8/12` vs `5/12`, `9/12` vs `6/12`), giảm đơn chưa xong (`4` vs `7`, `3` vs `6`), giảm thời gian chờ TB và giảm mạnh quãng đường/đơn (`39.60` vs `60.30 m`, `33.88` vs `53.61 m`).
* **Chi phí lập kế hoạch gọn nhẹ:** `A*, TC=ON` chỉ mất `6.59 ms` / `1409 nodes`, xấp xỉ `A*, TC=OFF` (`6.28 ms` / `1468 nodes`).

---

## 6. Kiểm thử và kiểm tra mã nguồn

```powershell
uv run ruff check core ui tests main_sim.py map_editor.py benchmark.py
uv run pytest -v
```
