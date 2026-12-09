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

## 2. Chạy Trình thiết kế Bản đồ (`map_editor.py`)

Mở ứng dụng với bản đồ mặc định (`config/default_map.json`):

```powershell
uv run python map_editor.py
```

Hoặc mở trực tiếp một file bản đồ `.json` cụ thể:

```powershell
uv run python map_editor.py config/vie_restaurant.json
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
  * Bảng **Map Readiness & Validation**: kiểm tra 5 tiêu chí đủ yếu tố, cảnh báo 25 edge cases và cho phép bấm vào từng lỗi để nhảy tới đối tượng trên canvas.
* **Thao tác nhanh:** `Ctrl+O` (Load JSON), `Ctrl+S` (Save), `Ctrl+Shift+S` (Export JSON), `Ctrl+Z` / `Ctrl+Y` (Undo/Redo), `Ctrl + Scroll` (Zoom).

---

## 3. Kiểm thử & Kiểm tra mã nguồn

```powershell
uv run ruff check core ui tests map_editor.py
uv run pytest -v
```
