# Điều hướng & Cơ chế An toàn (Navigation & Safety)

Tài liệu này giải thích cách robot tự hành nhận thức môi trường qua LiDAR, tìm đường toàn cục, né tránh chướng ngại vật động bằng Omni-DWA và xử lý bế tắc khi nhiều robot đi ngược chiều.

> Để xem công thức và tham số chi tiết, tham khảo [Tham số & Công thức Toán học](../reference/math-and-parameters.md).

---

## 1. Tại sao dùng OmniRobot 3-DOF thay vì xe 2 bánh vi sai?

Trong không gian nhà hàng chật hẹp giữa các dãy bàn ghế, robot vi sai (Differential Drive) thường phải xoay đầu nhiều lần tại chỗ để quay đầu hoặc lùi. **OmniRobot 3 bậc tự do (Holonomic)** có thể điều khiển độc lập $(v_{x,\text{body}}, v_{y,\text{body}}, \omega)$, cho phép:
* Trượt ngang ($v_{y,\text{body}}$) để né người hoặc robot đối diện mà không cần quay thân.
* Tiếp cận `service_waypoint` của bàn từ bất kỳ hướng nào mà không bắt buộc phải xoay mặt vào bàn, giúp rút ngắn thời gian phục vụ.

---

## 2. Nhận thức Cục bộ: LiDAR 360° & Local Occupancy Grid

Cảm biến LiDAR 360° đóng vai trò "đôi mắt" vật lý của từng robot:
* **Quét 4 lớp vật cản vật lý:** Tường tĩnh, Bàn & Ghế, Người (`PEOPLE`), và các `OmniRobot` khác.
* **Bỏ qua vùng ảo:** Các điểm đánh dấu logic (`Service Waypoint`, `Pickup Waypoint`, `Parking Zone`, đường dẫn quy hoạch) không phải vật cản vật lý nên tia LiDAR xuyên qua.
* **Tại sao cần Local Occupancy Grid ($8.0\text{m} \times 8.0\text{m}$)?**
  Thay vì chỉ lưu danh sách điểm rời rạc, mỗi robot chiếu các điểm chạm LiDAR vào cửa sổ lưới cục bộ $80 \times 80$ ô ($0.1\text{m/ô}$) xung quanh tâm robot ở mỗi bước $\Delta t$. Cơ chế này vừa phản ánh đúng bản đồ cục bộ cập nhật theo thời gian thực từ LiDAR, vừa cung cấp lớp hiển thị trực quan (`Local Occupancy Grid` debug layer) để kiểm chứng vùng nhận thức của robot.

---

## 3. Quy hoạch Toàn cục: A* và Dijkstra song song

* **Phồng vật cản tĩnh (Inflation):** Lưới toàn cục ($200 \times 140$ ô) phồng tường, bàn, ghế thêm $R_{\text{inflate}} = 0.30\text{m}$ ($3$ ô) — lớn hơn bán kính robot ($0.25\text{m}$) để đường đi toàn cục luôn giữ khoảng hở an toàn.
* **So sánh trực quan trên cùng bản đồ:** Mỗi robot lưu `planner_type` riêng (`"A*"` hoặc `"Dijkstra"`). Khi cho Robot 1 chạy A* và Robot 2 chạy Dijkstra, người quan sát có thể đối chiếu trực tiếp qua `Plan Time (ms)` và `Visited Nodes` (A* duyệt ít node hơn đáng kể nhờ heuristic Euclidean).
* **Khôi phục khi chuyển `Manual` $\rightarrow$ `Auto`:** Nếu người dùng lái tay làm robot đứng lẹm vào vùng phồng $0.30\text{m}$, thuật toán tự động chọn **ô lưới tự do gần tâm robot nhất** làm Start Node để tránh lỗi không tìm thấy đường.

---

## 4. Quy hoạch Cục bộ (Omni-DWA) & Chống kẹt Đối đầu

Đường dẫn A*/Dijkstra chỉ né vật cản tĩnh. Để né người (`PEOPLE`) và robot khác, mỗi robot chạy **Omni-DWA** trên cửa sổ động $V_d$ ($\Delta t = 0.05\text{s}$, dự đoán $T_{\text{predict}} = 1.2\text{s}$):

* **Lookahead Waypoint:** Robot bám theo điểm nhìn trước trên đường dẫn toàn cục (`heading_score`), giữ khoảng cách an toàn với điểm LiDAR (`clearance_score`, loại bỏ quỹ đạo cách vật cản $< 0.30\text{m}$), và ưu tiên tốc độ khi đường thoáng (`velocity_score`).
* **Giải quyết bế tắc đối xứng (Symmetrical Deadlock Resolution):**
  Khi hai robot giống hệt nhau đi ngược chiều trong hành lang hẹp, DWA thuần túy dễ rơi vào trạng thái dao động hoặc đứng kẹt đối đầu. Hệ thống giải quyết bằng 2 cơ chế kết hợp:
  1. **Right-Hand Rule Bias:** Khi phát hiện robot khác trong tầm $1.5\text{m}$ phía trước, cộng điểm thưởng cho quỹ đạo dịch chuyển sang bên phải thân robot ($v_{y,\text{body}} < 0$). Hai robot tự động lách về hai phía đối diện nhau.
  2. **Dynamic Priority:** Robot đang chở món (`DELIVERING_FOOD`) có ưu tiên cao hơn robot đi nhận đơn (`MOVING_TO_TABLE_ORDER`), và cao hơn robot rảnh quay về (`RETURNING`). Robot ưu tiên thấp hơn tự động tăng trọng số né tránh.

---

## 5. Lớp Phanh An toàn Cứng (Hard Safety Brake)

Là lớp bảo vệ cuối cùng ở ngưỡng $d_{\text{safe}} = R + 0.08\text{m} = 0.33\text{m}$:
* **Ở chế độ `Manual`:** Chiếu vector vận tốc $\mathbf{v}_{\text{cmd}}$ lên pháp tuyến của mọi điểm LiDAR có $d \le 0.33\text{m}$ để triệt tiêu thành phần hướng vào vật cản. Nhờ vậy, người lái có thể trượt dọc theo mép bàn hoặc lùi ra nhưng **tuyệt đối không thể đâm xuyên tường/bàn**.
* **Ở chế độ `Auto`:** Khi `PEOPLE` bất ngờ bước sát vào vùng $d \le 0.33\text{m}$, robot phanh đứng tức thời ($v_x = v_y = \omega = 0$) để đảm bảo an toàn tuyệt đối cho con người cho đến khi vật cản rời đi.
