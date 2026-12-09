# Điều phối Đội Robot, Nhà bếp & Xử lý Ngoại lệ (Fleet Coordination)

Tài liệu này giải thích kiến trúc khu vực bếp, quy trình phục vụ 2 pha, cơ chế gom đơn cuốn chiếu và cách hệ thống tự phục hồi trước các tình huống biên.

> Để tra cứu bảng chuyển trạng thái chi tiết của `OmniRobot` và `DishOrder`, xem [State Machine & Vòng đời Dữ liệu](../reference/state-machine-and-api.md).

---

## 1. Kiến trúc Nhà bếp 2 vùng chức năng

Khu vực bếp được tách thành hai vùng độc lập để tránh tắc nghẽn tại quầy lấy món:

1. **Bãi đỗ (`parking_zone`):** Vùng hình chữ nhật tự động chia thành các ô đỗ có khoảng cách tâm tối thiểu $2.5 R = 0.65\text{m}$.
   * Tổng số ô đỗ quyết định **giới hạn cứng $N_{\max}$** số robot tối đa trên bản đồ (nút `+ Add Robot` tự động khóa khi đạt $N_{\max}$).
   * `reserved_slots` cấp phát động ô đỗ trống gần cửa bếp nhất khi robot hoàn thành nhiệm vụ.
2. **Quầy Lấy/Trả món (`pickup_waypoints`):** Danh sách $K \ge 1$ điểm dừng dọc quầy bếp, quản lý bằng `reserved_waypoints`.
   * Nếu toàn bộ $K$ điểm đều đang bận, robot quay về bếp sẽ tự động lùi vào một ô trống trong `parking_zone` và chờ ở trạng thái `WAITING_PICKUP_SLOT` thay vì đứng chắn giữa lối đi.

---

## 2. Quy trình Phục vụ 2 Pha & Giao món Cuốn chiếu

Mỗi robot mang tối đa **3 khay (`capacity = 3`)**, mỗi khay chứa **1 món ăn**:

* **Phase 1 — Nhận Order:**
  Chỉ cần **1 robot rảnh** đi tới `service_waypoint` của bàn, đếm ngược $2.0\text{s}$ để lấy trọn phiếu order (không giới hạn số món trong phiếu), rồi mang về `pickup_waypoint` ở bếp. Ngay khi nộp phiếu tại quầy, bếp bắt đầu đếm ngược thời gian nấu (`prep_time`) **độc lập cho từng món**.
* **Phase 2 — Giao món Cuốn chiếu & Nearest Neighbor:**
  Món nào nấu xong trước lập tức vào hàng đợi `READY_FOR_DELIVERY`. Robot đang ở bếp gom tối đa **3 món** sẵn sàng lên khay và sắp xếp thứ tự ghé qua các bàn bằng thuật toán **Nearest Neighbor** tính từ vị trí hiện tại của robot để tối thiểu hóa quãng đường di chuyển.

### Tại sao giao cuốn chiếu theo từng món thay vì đợi đủ cả mâm?
* Một bàn có thể gọi cùng lúc nước uống (`2.0s – 4.5s`) và lẩu (`19.0s`). Giao cuốn chiếu giúp khách nhận đồ uống và khai vị ngay trong khi bếp vẫn đang nấu món chính.
* Nếu một bàn gọi $> 3$ món, hệ thống tự động chia tải cho nhiều robot phối hợp giao mà không bị kẹt giới hạn khay.

---

## 3. Cơ chế Xử lý Tình huống Biên (Edge Cases)

| Tình huống biên | Lý do thiết kế & Cách xử lý |
| :--- | :--- |
| **Gọi thêm món giữa chừng** | Nếu bàn đang chờ nhận phiếu (`PENDING_PICKUP`) hoặc robot đang đếm ngược tại bàn (`TAKING_ORDER`), món mới được **cộng dồn trực tiếp** vào phiếu hiện tại để tiết kiệm 1 lượt chạy. Nếu các món cũ đã vào bếp nấu/đang giao, món mới tạo thành lượt nhận order tiếp theo mà không làm gián đoạn các món đang xử lý. |
| **Người (`PEOPLE`) đứng chặn tâm Waypoint** | `PEOPLE` di chuyển Random Walk nên có thể vô tình đứng đè lên `service_waypoint`. Nếu robot đã vào bán kính $\le 0.8\text{m}$ quanh waypoint đích nhưng tâm bị chặn quá $2.0\text{s}$, robot được phép dừng phục vụ ngay tại vị trí an toàn hiện tại (miễn cách tâm bàn $\le 1.2\text{m}$). |
| **Xóa Robot đang làm nhiệm vụ (`- Remove Robot`)** | Để tránh mất đơn hàng của khách, hệ thống thu hồi tức thì: trả các món Phase 1 về `PENDING_PICKUP`, hoặc trả toàn bộ các món trên khay Phase 2 về hàng đợi `READY_FOR_DELIVERY` tại bếp để robot khác nhận thay. |
| **Chuyển `Auto` $\rightarrow$ `Manual` $\rightarrow$ `Auto`** | Toàn bộ nhiệm vụ, món trên khay và trạng thái trước đó (`prev_state`) được đóng băng và bảo toàn. Khi bật lại `Auto`, robot lập tức tính lại đường dẫn từ vị trí mới. |

---

## 4. Luồng Khách hàng (`Customer Flow`) & Vật cản Động Thực tế

Thay vì chỉ sinh người đi lại ngẫu nhiên toàn bản đồ, mô hình **Customer Group Flow** (`Entrance -> Table -> Eat -> Exit`) tạo ra dòng giao thông có mục đích trên các hành lang nối giữa cổng vào và bàn ăn:

* **Vật cản động trên hành lang:** Khi ở trạng thái `ENTERING` và `EXITING`, các thành viên trong nhóm di chuyển theo đường dẫn A* kết hợp social force nhẹ ($R = 0.25\text{ m}$), tạo thành lưu lượng người đi bộ thực tế buộc LiDAR 360°, Omni-DWA và Hard Safety Brake của đội robot phải nhường đường và né tránh động.
* **Tách biệt khỏi `service_waypoint` khi ngồi bàn:** Khi tới bàn đích (`SEATED_WAITING` và `EATING`), khách ngồi cố định trên các ghế (`chairs`) của bàn, không đứng chắn lên `service_waypoint` hay lối đi phục vụ. Nhờ vậy robot vẫn tiếp cận bàn ổn định, trong khi vẫn giữ cơ chế ngoại lệ kẹt waypoint ($\le 0.8\text{m}$ sau $2.0\text{s}$) để xử lý các tình huống có khách đang di chuyển ngang qua hoặc `Roaming People` đứng gần.
