# Đặc tả Giao diện Người dùng (UI/UX Specification)

Tài liệu tham chiếu giao diện và tương tác của hai ứng dụng PyQt5: `map_editor.py` và `main_sim.py`.

---

## 1. Ứng dụng 1: `map_editor.py` (Trình thiết kế bản đồ)

* **Canvas chính:** Lưới tọa độ mét ($20.0\text{m} \times 14.0\text{m}$), hỗ trợ `snap-to-grid` $0.1\text{m}$.
* **Thanh công cụ vẽ:**
  1. **Vẽ Tường:** Kéo thả hình chữ nhật.
  2. **Đặt Bàn + Ghế + Service Waypoint:** Tự động đánh số tăng dần (`Table 1, 2...`), cho phép kéo chỉnh vị trí `service_waypoint` cạnh bàn.
  3. **Khoanh vùng `Parking Zone`:** Hiển thị ngay sức chứa tối đa $N_{\max}$ tính được theo khoảng cách tâm $\ge 0.65\text{m}$.
  4. **Đặt `Pickup Waypoints`:** Thêm/chỉnh các điểm lấy món dọc quầy bếp.
  5. **Xóa đối tượng** & **`Export JSON` / `Load JSON`**.

---

## 2. Ứng dụng 2: `main_sim.py` (Phần mềm mô phỏng chính)

* **Vòng lặp thời gian thực:** `QTimer` chạy ở tần số $20\text{ Hz}$ ($\Delta t = 0.05\text{s}$).
* **Bố cục 2 cột:**

### Cột trái (70% chiều rộng) — Sàn Mô phỏng Nhà hàng (`sim_canvas.py`)
* Hiển thị tường, bàn đánh số, ghế, vùng bếp (`Parking Zone` & `Pickup Waypoints`), `PEOPLE` (vòng tròn $R = 0.25\text{m}$ có nhãn `PEOPLE`), và các `OmniRobot` (ID, số khay `0/3` – `3/3`, hệ trục thân $X_R$ đỏ / $Y_R$ xanh lá).
* Click chuột trực tiếp vào bất kỳ bàn nào sẽ mở `OrderDialog` (`order_dialog.py`) để chọn món + số lượng theo 5 nhóm (`category`) hoặc bấm `Random Order`.

### Cột phải (30% chiều rộng) — Bảng Điều khiển (`control_panel.py`)
1. **Khối 1 — Quản lý Đội Robot, Debug & Benchmark Metrics:**
   * `+ Add Robot` (tự khóa khi `len(robots) == N_max`), `- Remove Robot` (re-queue đơn/món đang xử lý).
   * Dropdown chọn Robot đang điều khiển (`active_robot`).
   * Nút chuyển `Auto` / `Manual` (hỗ trợ phím `W/S/A/D/Q/E` theo Body Frame).
   * Dropdown chọn thuật toán `A*` / `Dijkstra` riêng cho từng robot (tính lại đường đi ngay khi đổi).
   * **6 Checkbox lớp Debug:** `Global Grid`, `Local Occupancy Grid`, `Planned Path`, `LiDAR 360°`, `DWA Trajectories`, `Body Frame`.
   * **Chỉ số Benchmark (cho robot đang chọn):** `Plan Time: X.X ms`, `Visited Nodes: N`, `Distance: X.X m`.
2. **Khối 2 — Hàng đợi & Bàn chưa phục vụ:**
   * Bảng `QTableWidget` cập nhật thời gian thực 4 cột: `Bàn` | `Danh sách món` | `Trạng thái` (`Chờ nhận order` / `Đang nấu (Xs)` / `Chờ giao` / `Đang giao`) | `Robot`.
3. **Khối 3 — Điều khiển Kịch bản:**
   * Checkbox `Auto Random Order` + Slider tần suất gọi món (giây/đơn).
   * Slider số lượng `People` ($0 - 15$).
   * Cụm nút `Start / Pause / Reset`:
     * `Pause`: Đóng băng toàn bộ vật lý, bộ đếm nấu ăn và giao hàng, vẫn cho phép click xem thông tin robot/bàn.
     * `Reset`: Xóa sạch đơn hàng, đưa toàn bộ robot về `parking_zone`, đặt lại vị trí ngẫu nhiên cho `PEOPLE`.
