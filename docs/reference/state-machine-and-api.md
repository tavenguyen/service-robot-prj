# State Machine & Vòng đời Dữ liệu (State Machine Reference)

Tài liệu tham chiếu đầy đủ các trạng thái và điều kiện chuyển trạng thái của `OmniRobot`, `DishOrder`, `Table` và `Person`.

---

## 1. State Machine của `OmniRobot` (9 trạng thái)

| Trạng thái | Ý nghĩa | Điều kiện chuyển tiếp |
| :--- | :--- | :--- |
| `IDLE_IN_PARKING` | Đang đỗ trong `parking_zone`, chờ việc | $\rightarrow$ `MOVING_TO_TABLE_ORDER` (nhận đơn Phase 1)<br>$\rightarrow$ `AT_PICKUP_COUNTER` (bếp có món `READY_FOR_DELIVERY`) |
| `MOVING_TO_TABLE_ORDER` | Đang chạy tới `service_waypoint` của bàn | $\rightarrow$ `TAKING_ORDER` (tới waypoint hoặc kích hoạt ngoại lệ $\le 0.8\text{m}$ sau $2.0\text{s}$) |
| `TAKING_ORDER` | Đứng tại bàn, đếm ngược $2.0\text{s}$ nhận phiếu (cho phép cộng dồn món) | $\rightarrow$ `RETURNING_TO_PICKUP` (hết $2.0\text{s}$) |
| `RETURNING_TO_PICKUP` | Mang phiếu về quầy bếp hoặc vừa giao hết món và quay về | $\rightarrow$ `AT_PICKUP_COUNTER` (có `pickup_waypoint` trống)<br>$\rightarrow$ `WAITING_PICKUP_SLOT` (tất cả `pickup_waypoints` bận) |
| `WAITING_PICKUP_SLOT` | Tạm đỗ vào ô trống trong `parking_zone` chờ chỗ ở quầy | $\rightarrow$ `AT_PICKUP_COUNTER` (có `pickup_waypoint` trống) |
| `AT_PICKUP_COUNTER` | Đứng ở `pickup_waypoint` nộp phiếu (Phase 1) & nhận tối đa 3 món (Phase 2) | $\rightarrow$ `DELIVERING_FOOD` (nhận $1 - 3$ món lên khay)<br>$\rightarrow$ `IDLE_IN_PARKING` (không có món sẵn sàng, quay về bãi đỗ) |
| `DELIVERING_FOOD` | Chở $1 - 3$ món theo lộ trình Nearest Neighbor | $\rightarrow$ `SERVING_FOOD` (tới `service_waypoint` bàn kế tiếp) |
| `SERVING_FOOD` | Đứng tại bàn, đếm ngược $2.0\text{s}$ giao món | $\rightarrow$ `DELIVERING_FOOD` (còn món trên khay)<br>$\rightarrow$ `RETURNING_TO_PICKUP` (hết món & bếp có đơn chờ)<br>$\rightarrow$ `IDLE_IN_PARKING` (hết món & về `parking_zone`) |
| `MANUAL_OVERRIDE` | Đang bị người dùng điều khiển bằng `W/S/A/D/Q/E` (đóng băng bộ đếm, lưu `prev_state`) | $\rightarrow$ Khôi phục `prev_state` và tính lại A*/Dijkstra khi tắt Manual |

```mermaid
stateDiagram-v2
    [*] --> IDLE_IN_PARKING
    IDLE_IN_PARKING --> MOVING_TO_TABLE_ORDER: Nhận nhiệm vụ Phase 1
    IDLE_IN_PARKING --> AT_PICKUP_COUNTER: Bếp có món READY_FOR_DELIVERY
    MOVING_TO_TABLE_ORDER --> TAKING_ORDER: Tới service_waypoint
    TAKING_ORDER --> RETURNING_TO_PICKUP: Hết 2.0s nhận phiếu
    RETURNING_TO_PICKUP --> AT_PICKUP_COUNTER: Có pickup_waypoint trống
    RETURNING_TO_PICKUP --> WAITING_PICKUP_SLOT: Tất cả pickup_waypoints bận
    WAITING_PICKUP_SLOT --> AT_PICKUP_COUNTER: Có chỗ trống ở quầy
    AT_PICKUP_COUNTER --> IDLE_IN_PARKING: Không có món sẵn sàng
    AT_PICKUP_COUNTER --> DELIVERING_FOOD: Nhận 1..3 món lên khay
    DELIVERING_FOOD --> SERVING_FOOD: Tới bàn cần giao
    SERVING_FOOD --> DELIVERING_FOOD: Hết 2.0s & còn món trên khay
    SERVING_FOOD --> RETURNING_TO_PICKUP: Hết món & bếp có đơn chờ
    SERVING_FOOD --> IDLE_IN_PARKING: Hết món & về bãi đỗ
```

---

## 2. Vòng đời của `DishOrder` (6 trạng thái) & `Table`

Mỗi món ăn (`DishOrder`) chạy độc lập qua 6 trạng thái:

```text
PENDING_PICKUP ──▶ ORDER_COLLECTED ──▶ COOKING ──▶ READY_FOR_DELIVERY ──▶ IN_TRANSIT ──▶ DELIVERED
```

| Trạng thái `DishOrder` | Mô tả | Trạng thái hiển thị trên Bảng Order UI |
| :--- | :--- | :--- |
| `PENDING_PICKUP` | Khách vừa gọi món, đang chờ robot tới bàn | `Chờ nhận order` |
| `ORDER_COLLECTED` | Robot đã lấy phiếu tại bàn, đang mang về bếp | `Chờ nhận order` (kèm tên Robot) |
| `COOKING` | Bếp đang đếm ngược `prep_time` riêng của món | `Đang nấu (Xs)` |
| `READY_FOR_DELIVERY` | Nấu xong, đang chờ ở quầy bếp | `Chờ giao` |
| `IN_TRANSIT` | Đang nằm trên khay robot đi giao | `Đang giao` (kèm tên Robot) |
| `DELIVERED` | Đã giao xong cho khách | Xóa khỏi bảng hàng đợi chưa phục vụ |

* **Quy tắc trạng thái `Table`:** Do cơ chế giao cuốn chiếu, một bàn có thể đồng thời có món ở các trạng thái khác nhau (ví dụ: 1 món `DELIVERED`, 1 món `IN_TRANSIT`, 2 món `COOKING`). Bàn chỉ trở về trạng thái trống hoàn toàn khi **tất cả** `DishOrder` của bàn đạt `DELIVERED`.

---

## 3. State Machine của `Person` (Khách hàng — 5 trạng thái)

Mỗi nhóm khách hàng có kích thước $1 - \min(\text{số ghế}, 4)$ người, di chuyển theo luồng `Entrance -> Table -> Eat -> Exit`:

| Trạng thái | Ý nghĩa | Điều kiện chuyển tiếp |
| :--- | :--- | :--- |
| `ENTERING` | Spawn nối tiếp (`staggered` $0.6 - 0.9\text{s}$) theo nhóm tại `Entrance`, đi theo A* + social force nhẹ tới ghế trống của bàn đích | $\rightarrow$ `SEATED_WAITING` (khi tới ghế trống của bàn đích) |
| `SEATED_WAITING` | Ngồi cố định trên ghế bàn, phát sinh đơn gọi món (khi bật `Auto Customer Flow` hoặc người dùng đặt món trên bàn trống) | $\rightarrow$ `EATING` (toàn bộ `DishOrder` của bàn đạt `DELIVERED`) |
| `EATING` | Khách đang dùng bữa tại bàn, đếm ngược `eating_time` ($8.0 - 15.0\text{s}$) | $\rightarrow$ `EXITING` (hết `eating_time`) |
| `EXITING` | Cả nhóm đứng dậy rời bàn, đi theo A* + social force nhẹ tới `Entrance` gần nhất | $\rightarrow$ `EXITED` (khi ra tới vùng `Entrance`) |
| `EXITED` | Ra khỏi cổng, despawn và giải phóng bàn | Kết thúc vòng đời |

```mermaid
stateDiagram-v2
    [*] --> ENTERING: Spawn theo nhóm tại Entrance (staggered 0.6-0.9s)
    ENTERING --> SEATED_WAITING: Tới ghế trống của bàn đích
    SEATED_WAITING --> EATING: Toàn bộ DishOrder của bàn đạt DELIVERED
    EATING --> EXITING: Hết thời gian eating_time (8.0-15.0s)
    EXITING --> EXITED: Tới Entrance gần nhất
    EXITED --> [*]: Despawn & giải phóng bàn
```

* **Tương tác vật lý:** Khi ở trạng thái `ENTERING` và `EXITING`, mỗi `Person` đóng vai trò là **vật cản động vật lý** ($R = 0.25\text{ m}$) đối với cảm biến **LiDAR 360°**, bộ quy hoạch **Omni-DWA** và cơ chế **Hard Safety Brake** của robot.
