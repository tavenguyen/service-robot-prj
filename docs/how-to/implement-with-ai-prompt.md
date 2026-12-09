# Hướng dẫn Triển khai Hệ thống bằng AI Coding Assistant

Tài liệu hướng dẫn từng bước cách dùng **Master Prompt** để yêu cầu AI Coding Assistant (Antigravity, Claude Code, Cursor, OpenCode...) sinh mã nguồn `restaurant_robot_sim` đúng với đặc tả kiến trúc.

---

## Các bước thực hiện

1. **Chuẩn bị môi trường Python:** Đảm bảo máy có Python 3.10+ cùng thư viện `PyQt5` và `numpy`.
2. **Cung cấp ngữ cảnh:** Đính kèm hoặc trỏ AI tới thư mục `docs/reference/` (đặc biệt là [json-schemas.md](../reference/json-schemas.md) chứa danh sách 26 món ăn trong `config/menu.json`).
3. **Dán Master Prompt:** Sao chép toàn bộ nội dung trong khối dưới đây và gửi cho AI Coding Assistant.
4. **Kiểm tra sau khi sinh code:**
   * Chạy `python map_editor.py` để kiểm tra khả năng vẽ, tính $N_{\max}$ và xuất `.json`.
   * Chạy `python main_sim.py`, bật lần lượt 6 lớp Debug (`Global Grid`, `Local Occupancy Grid`, `Planned Path`, `LiDAR 360°`, `DWA Trajectories`, `Body Frame`) và kiểm thử đối chiếu `A*` vs `Dijkstra`.

---

## Master Prompt Hoàn Chỉnh

````markdown
Bạn là Kỹ sư Phần mềm Robotics cao cấp. Hãy xây dựng hệ thống mô phỏng đa robot phục vụ nhà hàng bằng Python và PyQt5 theo đúng đặc tả kiến trúc chi tiết dưới đây. Code phải tách biệt hoàn toàn tầng thuật toán (`core/`) với tầng giao diện (`ui/`), có comment giải thích rõ công thức toán học và thuật toán để phục vụ bảo vệ đồ án môn Robot Tự Hành.

### 1. CẤU TRÚC THƯ MỤC & MÔI TRƯỜNG
- Ngôn ngữ: Python 3.10+, thư viện: `PyQt5`, `numpy`.
- Tổ chức dự án gồm 2 ứng dụng độc lập:
  1. `map_editor.py`: Công cụ vẽ bản đồ nhà hàng và xuất ra file `.json`.
  2. `main_sim.py`: Phần mềm mô phỏng vận hành chính (lưu trạng thái runtime, đóng cửa sổ sẽ reset).
- Cấu trúc module:
  - `config/menu.json` & `config/default_map.json` (tạo sẵn thực đơn nhà hàng truyền thống Việt Nam 5 nhóm món theo `docs/reference/json-schemas.md` với `prep_time` tương đối theo độ phức tạp chế biến, và bản đồ nhà hàng mẫu 20m x 14m có tường bao, bếp 2 vùng, 6-8 bàn ăn có ghế và service_waypoint).
  - `core/models.py`: Data classes (`Table`, `DishOrder`, `KitchenZone`, `Wall`, `Person`, enum trạng thái Robot & Món ăn).
  - `core/occupancy_grid.py`: Bản đồ lưới toàn cục (Global Static Grid) & lưới cục bộ từ LiDAR (Local Occupancy Grid).
  - `core/global_planners.py`: Thuật toán `A*` và `Dijkstra` (8 hướng) + đo thời gian chạy (ms) và số node đã duyệt.
  - `core/lidar.py`: Cảm biến LiDAR 360° raycasting.
  - `core/omni_robot.py`: Động học OmniRobot 3-DOF, điều khiển Manual Body Frame, Safety Brake.
  - `core/dwa_planner.py`: Thuật toán Omni-DWA + chống kẹt đối đầu (Deadlock resolution).
  - `core/task_scheduler.py`: Điều phối 2 pha, bếp nấu từng món, chia tải tối đa 3 khay, lộ trình Nearest Neighbor, xử lý ngoại lệ.
  - `ui/sim_canvas.py`, `ui/order_dialog.py`, `ui/control_panel.py`.

### 2. HỆ TỌA ĐỘ & ĐỘNG HỌC OMNIROBOT
- **Tầng lõi (`core/`, `*.json`):** Hệ tọa độ Robotics chuẩn, đơn vị mét (m), góc radian (rad), gốc (0,0) ở góc dưới-trái, +X sang phải, +Y hướng lên trên, theta tăng ngược chiều kim đồng hồ.
- **Tầng giao diện (`ui/`):** Quy đổi sang pixel PyQt5 (+Y hướng xuống, 1m = 50px): `x_px = x * 50`, `y_px = (H - y) * 50`, `theta_px = -theta`.
- **OmniRobot (Bán kính R = 0.25m, 3 bậc tự do):**
  - Động học thuận từ Body Frame `(v_x_body, v_y_body, omega)` sang World Frame:
    `x_dot = v_x_body * cos(theta) - v_y_body * sin(theta)`
    `y_dot = v_x_body * sin(theta) + v_y_body * cos(theta)`
    `theta_dot = omega`
  - Giới hạn vận tốc & gia tốc: `sqrt(v_x^2 + v_y^2) <= 1.0 m/s`, `a_max = 2.0 m/s^2`, `|omega| <= 1.5 rad/s`, `alpha_max = 3.0 rad/s^2`.
  - Vẽ hệ trục tọa độ nhỏ `(X_R đỏ, Y_R xanh lá)` trên tâm mỗi robot.
  - **Chế độ Manual:** Điều khiển robot đang active theo Body Frame bằng phím `W/S` (±v_x_body), `A/D` (±v_y_body), `Q/E` (±omega).

### 3. CẢM BIẾN LIDAR 360°, BẢN ĐỒ LƯỚI & QUY HOẠCH QUỸ ĐẠO
- **LiDAR 360°:** Quét toàn vòng 120 tia (bước 3°), tầm xa 4.0m, nhiễu Gaussian `N(0, 0.01^2)`. Quét trúng 4 lớp vật cản vật lý: (1) Tường tĩnh, (2) Bàn & Ghế, (3) Người (`PEOPLE`), (4) Các `OmniRobot` khác. Bỏ qua các điểm/vùng ảo (waypoints, parking zone).
- **Local Occupancy Grid:** Mỗi robot duy trì cửa sổ lưới cục bộ 8.0m x 8.0m (80x80 ô, 0.1m/ô) quanh tâm robot, cập nhật trực tiếp từ các điểm chạm LiDAR mỗi bước thời gian để hiển thị trực quan khi bật debug.
- **Global Occupancy Grid & Global Planners (A* vs Dijkstra):**
  - Lưới toàn cục 200x140 ô (0.1m/ô), phồng (inflate) vật cản tĩnh thêm `0.30m` (3 ô).
  - Cài đặt cả `A*` (Euclidean heuristic) và `Dijkstra` (`h = 0`), di chuyển 8 hướng. Mỗi robot cấu hình thuật toán riêng biệt (chạy song song A* và Dijkstra trên cùng bản đồ). Đổi thuật toán giữa chừng trên UI sẽ lập tức tính lại đường đi từ vị trí hiện tại.
  - Nếu chuyển từ `Manual` sang `Auto` khi robot đang lẹm vào vùng phồng vật cản tĩnh, tự động tìm ô tự do (free cell) gần tâm robot nhất làm Start Node.
- **Omni-DWA & Chống kẹt (Deadlock Resolution):**
  - Lấy mẫu `(v_x, v_y, omega)` trong Dynamic Window (`dt = 0.05s`, dự đoán `T = 1.2s` qua 6 bước).
  - Hàm mục tiêu kết hợp: `heading_score` (hướng tới Lookahead Waypoint), `clearance_score` (khoảng cách tới điểm quét LiDAR, loại bỏ quỹ đạo cách vật cản < 0.30m), `velocity_score`, và **phạt chống kẹt**: ưu tiên né sang phải (`v_y_body < 0`) khi gặp robot đối diện trong tầm 1.5m + cấp độ ưu tiên động (`DELIVERING_FOOD` > `MOVING_TO_TABLE_ORDER` > `RETURNING`).
- **Lớp Phanh An toàn Cứng (Safety Zone d <= 0.33m):**
  - `Manual`: Chiếu vector vận tốc lên pháp tuyến các điểm LiDAR có `d <= 0.33m` để triệt tiêu hoàn toàn thành phần vận tốc hướng vào vật cản (cho phép trượt dọc hoặc lùi ra, cấm đâm xuyên).
  - `Auto`: Nếu vật cản động lọt vào `d <= 0.33m`, phanh cứng (`v_x = v_y = omega = 0`) chờ vật cản đi qua.

### 4. NHÀ BẾP, NGƯỜI (PEOPLE), STATE MACHINE & TASK SCHEDULER
- **Nhà bếp tách 2 vùng:**
  1. `parking_zone` (hình chữ nhật): Tự động chia ô đỗ (khoảng cách tâm >= 0.65m) để tính sức chứa tối đa `N_max`. Khóa nút `+ Add Robot` khi tổng robot đạt `N_max`. Dùng `reserved_slots` để gán ô đỗ trống gần cửa bếp nhất.
  2. `pickup_waypoints` (danh sách điểm dừng dọc quầy bếp): Quản lý bằng `reserved_waypoints`. Nếu tất cả đều bận, robot về bếp tạm vào `parking_zone` (`WAITING_PICKUP_SLOT`) chờ chỗ trống.
- **Người (`PEOPLE`):** Hình tròn bán kính 0.25m gắn nhãn `PEOPLE`, di chuyển Random Walk (0.4 - 0.6 m/s), tự đổi hướng ngẫu nhiên khi va chạm tường, bàn, người khác hoặc robot.
- **State Machine của Robot:** `IDLE_IN_PARKING`, `MOVING_TO_TABLE_ORDER`, `TAKING_ORDER`, `RETURNING_TO_PICKUP`, `WAITING_PICKUP_SLOT`, `AT_PICKUP_COUNTER`, `DELIVERING_FOOD`, `SERVING_FOOD`, `MANUAL_OVERRIDE`.
- **Quy trình Phục vụ 2 Pha & Gom đơn (Tối đa 3 khay/robot, 1 món = 1 khay):**
  - Click vào bàn mở dialog chọn món + số lượng theo nhóm (`category`) hoặc bấm Random từ `menu.json` (mỗi món có `prep_time` riêng từ 2.0s đến 19.0s tùy nhóm món), kèm chế độ `Auto Random Order`.
  - Nếu bàn đang chờ nhận order hoặc robot đang đếm ngược nhận order tại bàn đó mà gọi thêm món, cộng dồn trực tiếp vào phiếu hiện tại.
  - **Phase 1:** 1 robot rảnh tới `service_waypoint` của bàn (không yêu cầu xoay hướng mặt vào bàn) đếm ngược 2s lấy trọn phiếu order -> mang về `pickup_waypoint` bếp -> Bếp bắt đầu đếm ngược thời gian nấu từng món độc lập.
  - **Phase 2 (Giao cuốn chiếu):** Món nào nấu xong trước lập tức vào hàng đợi `READY_FOR_DELIVERY`. Robot tại bếp gom tối đa **3 món** sẵn sàng (có thể chia tải nhiều robot nếu 1 bàn gọi > 3 món), sắp xếp thứ tự ghé các bàn theo **Nearest Neighbor**, tới mỗi bàn đếm ngược 2s giao món rồi quay về bếp.
- **Xử lý Ngoại lệ bắt buộc:**
  - Nếu robot đã vào bán kính <= 0.8m quanh waypoint đích nhưng tâm waypoint bị `PEOPLE` chặn quá 2.0s, cho phép dừng phục vụ ngay tại vị trí an toàn hiện tại (cách tâm bàn <= 1.2m).
  - Xóa 1 robot đang làm nhiệm vụ sẽ tự động hoàn trả (re-queue) đơn nhận order hoặc các món đã nấu trên khay về hàng đợi để robot khác nhận thay.

### 5. GIAO DIỆN `main_sim.py` & `map_editor.py`
- `main_sim.py` chạy vòng lặp `QTimer` 20Hz (`dt = 0.05s`), chia 2 cột:
  - **Trái (70%):** Canvas nhà hàng + các checkbox bật/tắt lớp Debug: `Global Grid`, `Local Occupancy Grid`, `Planned Path`, `LiDAR 360°`, `DWA Trajectories`, `Body Frame`.
  - **Phải (30%):** (1) Quản lý đội Robot (`+ Add`, `- Remove`, chọn robot active, `Auto/Manual`, chọn `A*/Dijkstra` riêng từng robot, hiển thị thông số `Plan Time`, `Visited Nodes`, `Distance` của robot đang chọn), (2) Bảng thời gian thực lưu danh sách các món/bàn chưa phục vụ xong (`Bàn | Món | Trạng thái | Robot`), (3) Điều khiển kịch bản (`Auto Random Order` + slider tần suất, slider số lượng `People`, `Start / Pause / Reset`).
````
