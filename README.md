# `restaurant_robot_sim` — Mô phỏng Đa Robot Phục vụ Nhà hàng

Hệ thống thiết kế bản đồ và mô phỏng đội robot **3-DOF omnidirectional** phục vụ nhà hàng, viết bằng **Python 3.10+** và **PyQt5**. Tầng thuật toán và dữ liệu (`core/`) được tách độc lập khỏi tầng giao diện (`ui/`), đi kèm bộ công cụ **benchmark headless**, **tìm số robot tối ưu $R^*$ có cache**, **chẩn đoán nguyên nhân kẹt** và **đánh giá hành vi con người** theo kỷ luật chống *data leakage*.

Tài liệu kỹ thuật chuyên sâu theo chuẩn Diátaxis xem tại [docs/README.md](docs/README.md).

---

## 1. Kiến trúc Tổng quan & Cấu trúc Dự án

```mermaid
flowchart LR
    subgraph UI["Tầng Giao diện (PyQt5)"]
        ME["map_editor.py\n(Thiết kế bản đồ)"]
        MS["main_sim.py\n(Mô phỏng 20 Hz)"]
        FOD["ui/fleet_optimizer_dialog.py\n(Hộp thoại tìm R*)"]
    end
    subgraph CORE["Tầng Thuật toán & Dữ liệu (core/)"]
        MAP["map_io.py / map_validator.py\n(JSON, kiểm tra hợp lệ)"]
        TS["task_scheduler.py\n(FSM điều phối, parking, dispatch)"]
        GP["global_planners.py\n(A* / Dijkstra + traffic_cost)"]
        DWA["dwa_planner.py\n(Omni-DWA + Right-Hand Rule)"]
        SEN["lidar.py / occupancy_grid.py\n(LiDAR 360°, Local/Global Grid)"]
        PPL["people_sim.py / customer_flow.py\n(Social Force + A* replanning)"]
        OPT["fleet_optimizer.py\n(Cache R* theo SHA-256)"]
    end
    subgraph CLI["Công cụ Đánh giá Headless"]
        BM["benchmark.py"]
        DG["diagnose.py"]
        EH["eval_humans.py"]
    end

    ME --> MAP
    MS --> TS
    FOD --> OPT
    TS --> GP & DWA & SEN & PPL
    BM & DG & EH --> TS
    OPT --> BM
```

```text
service-robot-prj/
├── map_editor.py               # Trình thiết kế và kiểm tra bản đồ nhà hàng
├── main_sim.py                 # Phần mềm mô phỏng chính (20 Hz)
├── benchmark.py                # CLI benchmark A/B headless & tìm R* (--find-optimal)
├── diagnose.py                 # CLI chẩn đoán nguyên nhân gốc stuck & cổng Held-Out
├── eval_humans.py              # CLI đánh giá hành vi con người & tác động lên robot
├── config/
│   ├── menu.json               # Thực đơn nhà hàng Việt Nam (26 món, 5 nhóm)
│   ├── fleet_profiles.json     # Cache số robot tối ưu R* theo mã băm SHA-256 bản đồ
│   └── maps/
│       ├── default_map.json    # Bản đồ mặc định (20m × 14m, 8 bàn, 12 ô đỗ)
│       └── vie_restaurant.json # Bản đồ nhà hàng lớn (20m × 14m, 26 bàn, 20 ô đỗ)
├── core/                       # Thuật toán điều hướng, cảm biến, FSM, benchmark, chẩn đoán
├── ui/                         # Canvas PyQt5, ControlPanel, OrderDialog, FleetOptimizerDialog
├── tests/                      # 178 bài kiểm thử tự động (pytest + offscreen PyQt5)
└── docs/                       # Tài liệu kỹ thuật chi tiết theo chuẩn Diátaxis
```

---

## 2. Cài đặt & Chạy Nhanh

Dự án dùng [`uv`](https://docs.astral.sh/uv/) để quản lý môi trường ảo và phụ thuộc (`PyQt5`, `numpy`, `pytest`, `ruff`). Yêu cầu **Python 3.10+**.

```powershell
# 1. Cài đặt môi trường & thư viện
uv sync

# 2. Mở trình vẽ bản đồ
uv run python map_editor.py

# 3. Chạy mô phỏng chính (bản đồ mặc định hoặc bản đồ lớn)
uv run python main_sim.py
uv run python main_sim.py config/maps/vie_restaurant.json

# 4. Chạy các công cụ đánh giá headless
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario normal --robots 8 --duration 60 --drain 80 --planners A* Dijkstra --compare-traffic-cost --seeds 1
uv run python benchmark.py --find-optimal --map config/maps/vie_restaurant.json --scenario normal --seeds 1 2 3
uv run python diagnose.py --profiles config/fleet_profiles.json
uv run python eval_humans.py --map config/maps/vie_restaurant.json --scenario rush_hour --robots 8 --seeds 1 2 3 --compare-no-roaming
```

---

## 3. Hướng dẫn Tạo & Kiểm tra Bản đồ (`map_editor.py`)

Khởi chạy trình thiết kế:

```powershell
uv run python map_editor.py                                # mở default_map.json
uv run python map_editor.py config/maps/vie_restaurant.json # mở bản đồ có sẵn
```

### Quy trình 5 bước tạo một bản đồ hợp lệ

1. **Vẽ tường bao và vách ngăn** (phím `2` — `Wall`): kéo thả để tạo tường ngoài và khu vực bếp.
2. **Đặt bàn kèm ghế & điểm phục vụ** (phím `3` — `Table + Chairs`): chọn preset bố trí ghế (`2_tb`, `2_lr`, `4_sides`, `4_tb`) và phía đặt `service_waypoint`. Giữ hành lang tối thiểu `≥ 1.1–1.3 m` để robot và khách lưu thông thuận lợi.
3. **Khoanh vùng bãi đỗ bếp** (phím `4` — `Parking Zone`): hệ thống tự tính sức chứa tối đa $N_{\max}$ theo khoảng cách ô đỗ chuẩn **`PARKING_SLOT_SPACING = 0.90 m`** (ví dụ `default_map.json` có `12` ô, `vie_restaurant.json` có `20` ô).
4. **Đặt điểm lấy món tại quầy bếp** (phím `5` — `Pickup Waypoint`): đặt các mốc `P1, P2, ...` dọc mặt tiền quầy bếp (không bị vách che).
5. **Tạo cổng vào/ra cho khách** (phím `6` — `Entrance`): kéo thả các vùng `E1, E2, ...` ở mép tường để luồng khách đi vào và thoát ra.

### Phím tắt & Kiểm tra trước khi lưu

| Phím / Công cụ | Chức năng |
| :--- | :--- |
| `1` (`Select / Move`) | Chọn và kéo chỉnh tường, bàn, `service_waypoint`, `parking_zone`, `pickup_waypoint`, `entrance` |
| `2`–`6` | Các công cụ vẽ tường, bàn+ghế, bãi đỗ, điểm lấy món, cổng vào/ra |
| `7` / `Del` | Xóa đối tượng đang chọn |
| `Ctrl+O` / `Ctrl+S` / `Ctrl+Shift+S` | Mở / Lưu / Xuất file bản đồ `.json` |
| `Ctrl+Z` / `Ctrl+Y` | Hoàn tác / Làm lại (Undo / Redo) |
| `Ctrl + Scroll` | Phóng to / Thu nhỏ canvas |
| `Preview Inflation 0.30m` | Xem vùng phồng vật cản tĩnh dùng cho `A*`/`Dijkstra` |
| `Show Reachability` | Tô vùng đi tới được từ `Parking Zone` bằng BFS 8 hướng |
| `Map Readiness & Validation` | Kiểm tra 6 tiêu chí sẵn sàng; bấm vào từng cảnh báo để nhảy tới đối tượng lỗi |

Lưu file mới vào `config/maps/<ten_map>.json` để nạp ngay trong `main_sim.py`.

---

## 4. Hướng dẫn Chạy & Sử dụng Mô phỏng (`main_sim.py`)

### Cách nạp bản đồ
* **Mặc định:** `uv run python main_sim.py` (tự nạp `config/maps/default_map.json`).
* **Qua dòng lệnh:** `uv run python main_sim.py config/maps/vie_restaurant.json` (hoặc đường dẫn map tự vẽ).
* **Ngay trong giao diện:** menu `File -> Load Map JSON...` (`Ctrl+O`).

### Sử dụng các khu vực chính
1. **Canvas mô phỏng (70% bên trái):**
   * **Bấm vào bàn (`T1, T2, ...`)**: mở `OrderDialog` chọn món theo 5 nhóm (`26` món Việt Nam) hoặc bấm `Random Order`. Hệ thống tự sinh nhóm khách từ cổng `Entrance` đi tới bàn và **chờ khách ngồi đủ mới tạo đơn & xuất phát robot**.
   * **Bấm vào robot (`R1, R2, ...`)**: chọn `active_robot` để xem thông số hoặc chuyển sang chế độ lái tay.
   * **Phóng to / thu nhỏ:** cuộn chuột hoặc menu `View -> Zoom In / Out / Reset Zoom`.
2. **Bảng điều khiển bên phải (30%):**
   * **Quản lý đội robot:** `+ Add Robot` / `- Remove Robot` (giới hạn bởi $N_{\max}$ của `parking_zone`; khi xóa robot, đơn đang nhận được trả lại hàng đợi).
   * **Gợi ý số robot tối ưu $R^*$:** tự động tra cứu [config/fleet_profiles.json](config/fleet_profiles.json) theo **mã băm SHA-256 của bản đồ**. Khi map chưa có cache hoặc vừa sửa trong `map_editor.py`, hệ thống sẽ báo `Chưa có` và cho phép bấm `Tìm R*...` (hoặc menu `Tools -> Tìm số robot tối ưu (R*)...`). Bấm `Dùng R*` để áp dụng nhanh; người dùng vẫn tự do thêm/bớt robot tùy ý $\le N_{\max}$.
   * **So sánh thuật toán trực tiếp:** chuyển `A*` $\leftrightarrow$ `Dijkstra` riêng cho từng robot để đối chiếu `Plan Time (ms)`, `Visited Nodes` và `Distance (m)`.
   * **6 lớp hiển thị Debug:** `Global Grid`, `Local Occupancy Grid` (`8m × 8m`), `Planned Path`, `LiDAR 360°` (`120` tia), `DWA Trajectories`, `Body Frame` (trục `X` đỏ, `Y` xanh lá và 3 bánh xe omni).
   * **Chế độ lái tay (`Manual`):** `W/S` tiến/lùi, `A/D` trượt trái/phải, `Q/E` xoay CCW/CW theo Body Frame; lớp an toàn `Hard Safety Brake` (`0.33 m`) vẫn hoạt động để chống va chạm.
   * **Kịch bản tự động:** bật `Auto Customer Flow`, `Auto Random Order` (chỉnh chu kỳ bằng slider), slider `Roaming People` (`0–15`), và nút `Start` / `Pause` / `Reset`.

---

## 5. Tóm tắt các Chức năng Quan trọng

| Nhóm chức năng | Mô tả ngắn gọn | Module chính |
| :--- | :--- | :--- |
| **Thiết kế & Kiểm tra bản đồ** | Vẽ trực quan, Undo/Redo, xem vùng phồng `0.30 m`, BFS reachability, 6 tiêu chí validation | `map_editor.py`, `core/map_io.py`, `core/map_validator.py` |
| **Nhận thức thực tế (LiDAR-only cho người)** | Robot **chỉ** né người qua `robot.last_scan` (`120` tia, nhiễu Gauss), còn vị trí các robot khác được chia sẻ qua hệ thống Fleet Management | `core/lidar.py`, `core/occupancy_grid.py`, `core/omni_robot.py` |
| **Đơn hàng gắn với luồng khách thật** | Khách đi từ cổng vào, ngồi đủ ghế (`SEATED_WAITING`) thì mới phát sinh `DishOrder` và điều động robot | `core/customer_flow.py`, `core/task_scheduler.py` |
| **Traffic-Aware Cooperative Routing** | Bản đồ chi phí mềm `traffic_cost` (chuẩn hóa theo `res = 0.10 m`, chống cộng chồng lấp, trần `0.25`/ô) giúp rải robot sang hành lang song song | `core/global_planners.py`, `core/task_scheduler.py` |
| **Parking Back-to-Front & Dispatch thông thoáng** | Xếp chỗ đậu theo **hàng sâu nhất trước** (chừa trống hàng cửa, kể cả khi đổi slot bị chắn); chọn robot thông thoáng không bị `start_snapped` ở hàng ngoài gần đích nhất | `core/task_scheduler.py` |
| **Né đối đầu cho robot omni & Stuck Recovery** | Right-Hand Rule tính theo **vector hướng di chuyển (`lookahead`)** thay vì góc thân `theta`; tie-break ID số (`R2 < R10`); phát hiện kẹt theo tiến độ & recovery dò hướng trống bằng LiDAR | `core/dwa_planner.py`, `core/task_scheduler.py` |
| **Mô phỏng con người linh hoạt & mượt** | Social Force có hysteresis chống giật, replan `A*` khi bị robot chặn (cả nhóm 4 người), luồn khe ghế hẹp nhưng **siết chặt biên bàn `table.bounds`** | `core/people_sim.py`, `core/customer_flow.py` |
| **Tìm $R^*$ có cache SHA-256 & Tối ưu hiệu năng** | Tự nhận diện map thay đổi qua hash nội dung; `StaticObstacleIndex` (`pad=0.40 m`), LiDAR range culling `4.0 m`, DWA AABB culling, A* `bytes` phẳng, `_active_orders` $O(N_{\text{active}})$ | `core/fleet_optimizer.py`, `ui/fleet_optimizer_dialog.py`, `ui/sim_canvas.py` |

---

## 6. Kiến thức Nền tảng (Phục vụ Báo cáo & Thuyết trình)

### 6.1. Hệ tọa độ & Động học Robot 3-DOF Omnidirectional
* **Hệ tọa độ thế giới (World Frame):** chuẩn Robotics — `+X` sang phải, `+Y` hướng lên trên, góc quay `+θ` ngược chiều kim đồng hồ (CCW), đơn vị mét (`m`). Khi vẽ lên màn hình PyQt5 (`+Y` hướng xuống), tầng `ui/coord_transform.py` đảo trục `Y`.
* **Chuyển đổi vận tốc giữa Body Frame $(v_{x,b}, v_{y,b}, \omega)$ và World Frame $(v_{x,w}, v_{y,w}, \omega)$:**
  $$v_{x,w} = v_{x,b}\cos\theta - v_{y,b}\sin\theta, \qquad v_{y,w} = v_{x,b}\sin\theta + v_{y,b}\cos\theta$$
* Giới hạn động học chính: bán kính robot `0.25 m`, `v_max = 1.0 m/s`, `a_max = 2.0 m/s²`, `ω_max = 1.5 rad/s`, `α_max = 3.0 rad/s²`, khay tối đa `3` món, chu kỳ mô phỏng `dt = 0.05 s` (`20 Hz`).

### 6.2. Cảm biến LiDAR 360° & Lưới Chiếm chỗ (Occupancy Grid)
* **LiDAR 2D:** `120` tia quét $360^\circ$, tầm tối đa `4.0 m`, nhiễu Gauss `σ = 0.01 m` (có thể tắt khi kiểm thử xác định). Sử dụng phép giao tia với AABB (tường/bàn) và hình tròn (ghế/người/robot khác).
* **Global Occupancy Grid:** độ phân giải `0.10 m/ô`, phồng vật cản tĩnh `inflation_radius = 0.30 m` (bán kính robot + lề an toàn).
* **Local Occupancy Grid:** cửa sổ trượt `8m × 8m` (`80 × 80` ô) cập nhật trực tiếp từ điểm hit của LiDAR.

### 6.3. Lập kế hoạch Toàn cục: `A*` vs `Dijkstra` + Soft Traffic Cost
* Cả hai chạy trên lưới 8 hướng (`step_cost = 0.10 m` thẳng, `0.1414 m` chéo), có luật chống cắt góc tường:
  * **`Dijkstra`:** $f(n) = g(n)$ — mở rộng đều theo chi phí tích lũy, tối ưu nhưng duyệt nhiều node.
  * **`A*`:** $f(n) = g(n) + h(n)$ với $h(n) = \text{Euclid}(n, \text{goal})$ — mở rộng có định hướng, nhanh hơn đáng kể.
* **Soft Traffic Cost:** cộng chi phí mềm từ vị trí (`+0.12` trong `±0.3 m`) và `global_path` (`+0.06` trong `±0.2 m`, không cộng chồng lấp cho cùng 1 robot) của các robot đang hoạt động ngoài bãi đỗ, chặn trần `0.25`/ô và xóa cost trong `0.8 m` quanh điểm xuất phát/đích để tách làn tự nhiên mà không gây đi vòng quá xa.

### 6.4. Lập kế hoạch Cục bộ: `Omni-DWA` + Right-Hand Rule + Safety Brake
* **Dynamic Window Approach (Omni-DWA):** lấy mẫu vận tốc $(v_x, v_y, \omega)$ nằm trong cửa sổ gia tốc khả thi $V_d$, mô phỏng quỹ đạo trong `1.2 s` (`6` bước), loại quỹ đạo có khoảng hở `< 0.30 m`, và chấm điểm theo hàm:
  $$\text{Score} = w_\alpha \cdot \text{Heading} + w_\beta \cdot \text{Clearance} + w_\gamma \cdot \text{Velocity} + w_\delta \cdot \text{RightHand}$$
* **Travel-Frame Right-Hand Rule (dành cho robot omni):** vì góc thân $\theta$ của robot omni có thể lệch hướng đi, vector **bên phải** được tính từ hướng `lookahead` chuẩn hóa $(u_x, u_y)$ là $\vec{r}_{\text{world}} = (u_y, -u_x)$, đảm bảo 2 robot đi ngược chiều luôn né về 2 phía đối lập.
* **Quyền ưu tiên động & tie-break:** `DELIVERING_FOOD (3) > MOVING_TO_TABLE_ORDER (2) > trạng thái khác (1)`. Nếu bằng quyền, dùng **ID số tự nhiên** (`robot_id_sort_key`: `R2 < R10`).
* **Hard Safety Brake:** tầng chặn va chạm cuối cùng (`d_safe = 0.33 m`) áp dụng cho cả chế độ `Auto` và `Manual`.

### 6.5. Điều phối Đội Robot & Mô phỏng Con người
* **FSM `OmniRobot` (9 trạng thái):** `IDLE_IN_PARKING`, `MOVING_TO_TABLE_ORDER`, `TAKING_ORDER`, `RETURNING_TO_PICKUP`, `WAITING_PICKUP_SLOT`, `AT_PICKUP_COUNTER`, `DELIVERING_FOOD`, `SERVING_FOOD`, `MANUAL_OVERRIDE`.
* **Vòng đời `DishOrder` (6 trạng thái):** `PENDING_PICKUP` → `ORDER_COLLECTED` → `COOKING` → `READY_FOR_DELIVERY` → `IN_TRANSIT` → `DELIVERED`.
* **Social Force + `A*` Replanning cho người:** khách và roaming people tránh nhau và tránh robot bằng lực đẩy tiếp tuyến có hysteresis (giảm giật lắc). Khi bị robot chắn đường quá `1.0 s`, khách tự (cùng đồng đội gần đó) tính lại đường `A*` vòng sang hướng khác hoặc luồn qua khe ghế hẹp nhưng luôn giữ cứng giới hạn `table.bounds`.

### 6.6. Đánh giá Định lượng & Chống Data Leakage
Để tránh tối ưu "quá khớp" (*overfitting*) vào riêng một bản đồ hay vài seed, hệ thống tách rõ:
* **Tập Dev** (chẩn đoán tìm lỗi): `vie_restaurant.json`, `normal`, `seeds = [1, 2, 3]`.
* **Tập Held-Out** (kiểm chứng tổng quát, không dùng để tune): `default_map.json` + `vie_restaurant.json`, `rush_hour`, `seeds = [101, 102, 103]`.
* Mọi thay đổi thuật toán chỉ được chấp nhận khi vượt qua cổng `--compare` (không va chạm, không tụt giảm trên Held-Out).

---

## 7. Công cụ Đánh giá & Kết quả Thực nghiệm

### 7.1. So sánh `A*` vs `Dijkstra` và `traffic_cost` (`benchmark.py`)

```powershell
# Chạy so sánh A/B với luồng khách tất định dùng chung giữa các cấu hình
uv run python benchmark.py --map config/maps/vie_restaurant.json --scenario normal --robots 8 --duration 60 --drain 80 --planners A* Dijkstra --compare-traffic-cost --seeds 1

# Tìm số lượng robot tối ưu R* và lưu cache (tự bỏ qua chạy lại nếu map không đổi; thêm --force để ép chạy)
uv run python benchmark.py --find-optimal --map config/maps/vie_restaurant.json --scenario normal --seeds 1 2 3
```

**Kết quả trên `vie_restaurant.json` (`normal`, `R=8`, `60s + 80s`, `seed=1`, `lidar_noise=True`):**

| Cấu hình | Đơn giao | Chưa xong | Chờ TB (s) | Quãng đường/đơn (m) | Stuck | Va chạm R-R / R-P | Plan (ms) | Nodes | Step (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A*, TC=ON, R=8, normal` | **10/12** | **2** | **75.04** | **35.73** | **6** | 0 / 0 | **4.72** | 1644 | **3.88** |
| `A*, TC=OFF, R=8, normal` | 5/12 | 7 | 64.75 | 67.92 | 16 | 0 / 0 | 5.47 | 1249 | 6.31 |
| `Dijkstra, TC=ON, R=8, normal` | **9/12** | **3** | **70.35** | **33.88** | **5** | 0 / 0 | 18.16 | 4362 | 5.23 |
| `Dijkstra, TC=OFF, R=8, normal` | 6/12 | 6 | 73.00 | 53.61 | 11 | 0 / 0 | 16.47 | 4310 | 5.49 |

* `A*, TC=ON` giao **gấp đôi** `A*, TC=OFF` (`10/12` vs `5/12`), giảm `stuck` từ `16 → 6` (`-62.5%`) và gần như giảm nửa quãng đường/đơn (`67.92 → 35.73 m`) với `0 / 0` va chạm.
* `A*` nhanh hơn `Dijkstra` khoảng **`3.8×`** về thời gian lập kế hoạch (`4.72 ms` vs `18.16 ms`).

### 7.2. Số lượng Robot Tối ưu $R^*$ (cache sẵn tại `config/fleet_profiles.json`)

| Bản đồ | Kịch bản | $N_{\max}$ | **$R^*$ khuyến nghị** | Hoàn thành | Chờ TB (s) | Stuck TB | Va chạm |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `default_map.json` | `normal` | 12 | **5** | 100.0% | 60.86 | 0.33 | 0 |
| `default_map.json` | `rush_hour` | 12 | **8** | 100.0% | 67.35 | 3.33 | 0 |
| `vie_restaurant.json` | `normal` | 20 | **4** | 97.3% | 74.87 | 2.33 | 0 |

### 7.3. Chẩn đoán Nguyên nhân Kẹt & Đánh giá Con người (`diagnose.py`, `eval_humans.py`)

```powershell
# Phân tích nhanh Pareto front & congestion dip từ cache
uv run python diagnose.py --profiles config/fleet_profiles.json

# Chẩn đoán sâu root cause + wait breakdown + heatmap ASCII
uv run python diagnose.py --map config/maps/vie_restaurant.json --robots 8 --seeds 1 2 3

# Kiểm chứng chống data leakage trên tập Held-Out
uv run python diagnose.py --holdout-suite --export-json reports/holdout_baseline.json
uv run python diagnose.py --compare reports/holdout_baseline.json reports/holdout_candidate.json

# Đánh giá độ mượt, an toàn & tác động của con người lên đội robot
uv run python eval_humans.py --map config/maps/vie_restaurant.json --scenario rush_hour --robots 8 --seeds 1 2 3 --compare-no-roaming
```

* **Từ `diagnose.py` (`vie_restaurant.json`, `normal`, `R=8`, `seeds=[1, 2, 3]`):** `BLOCKED_BY_ROBOT` chiếm **`92.3%`** (`24/26`) sự kiện `stuck`, `PARKING_CONGESTION = 0%`, `WAITING_PICKUP_QUEUE = 0%`; `~90%` thời gian chờ đến từ di chuyển/điều phối robot (`cook_s` chỉ `7.59 s`).
* **Từ `eval_humans.py` (`vie_restaurant.json`, `rush_hour`, `R=8`, `seeds=[1, 2, 3]`):** **`0` lần** người đi xuyên robot (`P-R intr=0`), **`0` lần** người đi xuyên bàn (`P-T intr=0`), độ giật của khách chỉ **`0.34%`** (`1.66%` khi có `8` roaming people), và **`72.7%`** tình huống người chủ động nhường robot đang giao món.

### 7.4. Kết quả Tối ưu Hiệu năng (tải cao điểm `16` robot, `41` người)

| Chỉ số | Trước tối ưu | **Sau tối ưu** | Cải thiện |
| :--- | :---: | :---: | :---: |
| `avg_step_ms` (400 bước cao điểm) | `23.80 ms` | **`10.84 ms`** | **2.2× nhanh hơn** |
| `p95_step_ms` | `30.87 ms` | **`17.01 ms`** | **1.8× nhanh hơn** |
| `max_step_ms` (đỉnh giật) | `437.55 ms` | **`121.20 ms`** | **-72.3%** |
| GUI `step_once + repaint` (16R, 8 roam) | — | **`avg=12.69 ms`, `max=19.09 ms`, `over50ms=0`** | **Mượt 20 FPS** |

---

## 8. Kiểm thử & Kiểm tra Mã nguồn

```powershell
uv run ruff check core ui tests main_sim.py map_editor.py benchmark.py diagnose.py eval_humans.py
uv run pytest -q
```

Trạng thái hiện tại: **`ruff check`: All checks passed**, **`pytest`: 178 passed**.

---

## 9. Tài liệu Chuyên sâu

* [docs/README.md](docs/README.md) — Mục lục toàn bộ tài liệu theo chuẩn Diátaxis.
* [docs/explanation/architecture-overview.md](docs/explanation/architecture-overview.md) — Kiến trúc tổng quan & vòng lặp $20\text{ Hz}$.
* [docs/explanation/navigation-and-safety.md](docs/explanation/navigation-and-safety.md) — OmniRobot, LiDAR, A*/Dijkstra, Omni-DWA & Safety Brake.
* [docs/explanation/fleet-coordination.md](docs/explanation/fleet-coordination.md) — Điều phối đội robot & nhà bếp 2 vùng.
* [docs/reference/math-and-parameters.md](docs/reference/math-and-parameters.md) — Công thức toán học và bảng tham số đầy đủ.
* [docs/reference/state-machine-and-api.md](docs/reference/state-machine-and-api.md) — Sơ đồ FSM của `OmniRobot` và vòng đời `DishOrder`.
