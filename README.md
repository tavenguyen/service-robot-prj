# `restaurant_robot_sim` — Mô phỏng Đa Robot Phục vụ Nhà hàng

Hệ thống thiết kế bản đồ và mô phỏng đội robot phục vụ nhà hàng sử dụng **Python 3.10+** và **PyQt5**, tách biệt tầng thuật toán/dữ liệu (`core/`) khỏi tầng giao diện (`ui/`).

Xem tài liệu kỹ thuật đầy đủ tại [docs/README.md](docs/README.md).

---

## 1. Cài đặt môi trường

Dự án sử dụng [`uv`](https://docs.astral.sh/uv/) để quản lý virtual environment và dependencies (`PyQt5`, `numpy`, `pytest`, `ruff`):

```powershell
uv sync
```

---

## 2. Cấu trúc Thư mục Dữ liệu (`config/`)

Thư mục `config/` được phân tách rõ ràng giữa **bản đồ nhà hàng** và **thực đơn**:

```text
config/
├── menu.json                   # Thực đơn nhà hàng Việt Nam (26 món, 5 nhóm)
└── maps/                       # Thư mục chứa toàn bộ file bản đồ (.json)
    ├── default_map.json        # Bản đồ mặc định (20m x 14m, 8 bàn, 24 ô đỗ)
    └── vie_restaurant.json     # Bản đồ nhà hàng mẫu lớn (20m x 14m, 26 bàn, 35 ô đỗ)
```

---

## 3. Chạy Trình thiết kế Bản đồ (`map_editor.py`)

Mở ứng dụng với bản đồ mặc định (`config/maps/default_map.json`):

```powershell
uv run python map_editor.py
```

Hoặc mở trực tiếp một bản đồ có sẵn (ví dụ `vie_restaurant.json`):

```powershell
uv run python map_editor.py config/maps/vie_restaurant.json
```

### Tính năng chính & Phím tắt trên `map_editor.py`
* **Công cụ vẽ (phím `1`–`7`):**
  * `1`: `Select / Move` — chọn và kéo chỉnh tường, bàn, `service_waypoint`, `parking_zone`, `pickup_waypoint`, `entrance`.
  * `2`: `Wall` — kéo thả vẽ tường.
  * `3`: `Table + Chairs` — đặt bàn kèm ghế và `service_waypoint` theo preset.
  * `4`: `Parking Zone` — khoanh vùng bãi đỗ bếp, tự động tính sức chứa tối đa $N_{\max}$ ($\ge 0.65\text{ m}$).
  * `5`: `Pickup Waypoint` — đặt điểm lấy món dọc quầy bếp.
  * `6`: `Entrance` — kéo thả vùng cổng vào/ra (`E1, E2...`) cho luồng khách hàng.
  * `7` / `Del`: Xóa đối tượng đang chọn.
* **Kiểm tra & Rà soát bản đồ:**
  * Checkbox `Preview Inflation 0.30m`: hiển thị vùng phồng vật cản tĩnh cho A*/Dijkstra.
  * Checkbox `Show Reachability`: tô vùng đi tới được từ `Parking Zone` bằng BFS 8 hướng.
  * Bảng **Map Readiness & Validation**: kiểm tra 6 tiêu chí sẵn sàng, cảnh báo edge cases và cho phép bấm vào từng lỗi để nhảy tới đối tượng trên canvas.
* **Thao tác nhanh:** `Ctrl+O` (Load JSON), `Ctrl+S` (Save), `Ctrl+Shift+S` (Export JSON), `Ctrl+Z` / `Ctrl+Y` (Undo/Redo), `Ctrl + Scroll` (Zoom).

---

## 4. Chạy Phần mềm Mô phỏng Chính (`main_sim.py`)

### Khởi chạy & Load Bản đồ
* **Chạy với bản đồ mặc định (`config/maps/default_map.json`):**
  ```powershell
  uv run python main_sim.py
  ```
* **Load trực tiếp bản đồ có sẵn qua dòng lệnh (ví dụ `vie_restaurant.json`):**
  ```powershell
  uv run python main_sim.py config/maps/vie_restaurant.json
  ```
* **Hoặc load bản đồ ngay trong giao diện:** Chọn menu **`File -> Load Map JSON...`** (phím tắt `Ctrl+O`), chọn bất kỳ file `.json` nào trong thư mục `config/maps/` (hoặc bản đồ bạn tự thiết kế từ `map_editor.py`).

### Hướng dẫn Sử dụng trên `main_sim.py`
1. **Đặt món & Chọn Robot (Canvas bên trái — 70%):**
   * **Click trực tiếp vào bất kỳ bàn nào** (`T1`, `T2`, ...) để mở `OrderDialog` chọn món theo 5 nhóm hoặc bấm **`Random Order`** (1-click). Hệ thống tự động spawn nhóm khách từ cổng `Entrance` đi tới bàn (Hybrid Trigger).
   * **Click vào robot** (`R1`, `R2`, ...) để chọn làm `active_robot` theo dõi chỉ số hoặc điều khiển tay.
2. **6 lớp Debug bật/tắt độc lập:** `Global Grid`, `Local Occupancy Grid` ($8\text{m} \times 8\text{m}$), `Planned Path`, `LiDAR 360°` ($120$ tia), `DWA Trajectories`, `Body Frame` (trục `X` đỏ / `Y` xanh lá + 3 bánh xe omni).
3. **Quản lý Đội Robot & Benchmark (Panel bên phải — 30%):**
   * `+ Add Robot` (tự khóa tại sức chứa $N_{\max}$ của `parking_zone`), `- Remove Robot` (tự động hoàn trả đơn về hàng đợi).
   * Đổi thuật toán `A*` $\leftrightarrow$ `Dijkstra` riêng từng robot để đối chiếu `Plan Time (ms)`, `Visited Nodes`, `Distance (m)`.
   * Chế độ **`Manual`** (`W/S` tiến/lùi, `A/D` trượt trái/phải, `Q/E` xoay theo Body Frame), có lớp bảo vệ `Hard Safety Brake` ($d_{\text{safe}} = 0.33\text{ m}$).
4. **Kịch bản & Điều khiển:** `Auto Customer Flow`, `Auto Random Order` + slider chu kỳ, slider `Roaming People` ($0 - 15$), và cụm nút **`Start` / `Pause` / `Reset`**.

---

## 5. Kiểm thử & Kiểm tra mã nguồn

```powershell
uv run ruff check core ui tests main_sim.py map_editor.py
uv run pytest -v
```
