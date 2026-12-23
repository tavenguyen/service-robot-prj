# Tóm tắt kiến thức nền tảng (phục vụ báo cáo)

Tài liệu này gom các khái niệm, công thức và giả thiết kỹ thuật mà `restaurant_robot_sim` sử dụng. Dùng khi cần ôn lý thuyết hoặc chuẩn bị slide và phần hỏi đáp.

## 1. Hệ tọa độ và động học robot 3-DOF omnidirectional

Hệ tọa độ thế giới (World Frame) theo quy ước robotics: trục `+X` sang phải, trục `+Y` hướng lên trên, góc quay `+θ` ngược chiều kim đồng hồ (CCW), đơn vị mét (`m`). Khi vẽ lên màn hình PyQt5 (nơi trục `+Y` hướng xuống), `ui/coord_transform.py` đảo chiều trục `Y`.

Vận tốc trong Body Frame $(v_{x,b}, v_{y,b}, \omega)$ chuyển sang World Frame $(v_{x,w}, v_{y,w}, \omega)$ bằng phép quay 2D:

$$v_{x,w} = v_{x,b}\cos\theta - v_{y,b}\sin\theta, \qquad v_{y,w} = v_{x,b}\sin\theta + v_{y,b}\cos\theta$$

Thông số động học đang dùng trong `core/models.py`:

| Thông số | Giá trị | Ý nghĩa |
| --- | :---: | --- |
| `ROBOT_RADIUS` | `0.25 m` | Bán kính thân robot (đường kính `0.50 m`) |
| `ROBOT_V_MAX` | `1.0 m/s` | Tốc độ tịnh tiến tối đa |
| `ROBOT_A_MAX` | `2.0 m/s²` | Gia tốc tịnh tiến tối đa |
| `ROBOT_OMEGA_MAX` | `1.5 rad/s` | Vận tốc góc tối đa |
| `ROBOT_ALPHA_MAX` | `3.0 rad/s²` | Gia tốc góc tối đa |
| `ROBOT_TRAY_CAPACITY` | `3 món` | Sức chứa khay giao hàng |
| `SIM_DT` | `0.05 s` | Chu kỳ cập nhật mô phỏng (`20 Hz`) |

## 2. Cảm biến LiDAR 360° và lưới chiếm chỗ (Occupancy Grid)

Mỗi robot mang một cảm biến LiDAR 2D mô phỏng (`core/lidar.py`): `120` tia quét đều quanh $360^\circ$, tầm tối đa `4.0 m`, nhiễu Gauss `σ = 0.01 m` (có thể tắt khi chạy test xác định). Thuật toán tìm giao điểm tia với hộp AABB (tường, bàn) và hình tròn (ghế, người, robot khác).

Để tránh robot biết trước tọa độ người kiểu "nhìn xuyên tường", robot chỉ né người từ điểm hit thực tế của `robot.last_scan`. Tọa độ các robot khác được chia sẻ qua tầng điều phối đội xe (Fleet Management), giống mô hình robot nhà hàng thực tế.

Hai loại lưới chiếm chỗ (`core/occupancy_grid.py`):

- Global Occupancy Grid: độ phân giải `0.10 m/ô`, phồng vật cản tĩnh `inflation_radius = 0.30 m` (bán kính robot cộng lề an toàn).
- Local Occupancy Grid: cửa sổ trượt `8m × 8m` (`80 × 80` ô) cập nhật trực tiếp từ điểm hit LiDAR quanh robot.

## 3. Lập kế hoạch đường đi toàn cục: A*, Dijkstra và Traffic Cost

Cả `A*` và `Dijkstra` (`core/global_planners.py`) chạy trên lưới 8 hướng với chi phí bước đi theo mét (`0.10 m` đi thẳng, `0.1414 m` đi chéo) và luật chống cắt góc tường.

- `Dijkstra` dùng $f(n) = g(n)$, mở rộng đều theo chi phí tích lũy nên duyệt nhiều node nhưng chắc chắn tối ưu.
- `A*` dùng $f(n) = g(n) + h(n)$ với $h(n) = \text{Euclid}(n, \text{goal})$, mở rộng có định hướng nên nhanh hơn rõ rệt trong nhà hàng nhiều vách ngăn.

Để giảm tình trạng nhiều robot dồn vào cùng một hành lang, `TaskScheduler` cộng thêm bản đồ chi phí mềm `traffic_cost` theo tỷ lệ kích thước ô (`res = 0.10 m`): `+0.12` quanh vị trí các robot đang hoạt động ngoài bãi đỗ (`±0.3 m`) và `+0.06` dọc `global_path` (`±0.2 m`, dùng bộ đệm riêng cho từng robot để không cộng chồng lấp). Tổng chi phí cộng thêm bị chặn trần ở `0.25`/ô và xóa về `0` trong bán kính `0.8 m` quanh điểm xuất phát và đích để tránh đi vòng quá xa ở cửa ra hoặc cạnh bàn.

## 4. Lập kế hoạch cục bộ: Omni-DWA, Right-Hand Rule và Safety Brake

Dynamic Window Approach cho robot omni (`core/dwa_planner.py`) lấy mẫu các bộ $(v_x, v_y, \omega)$ nằm trong cửa sổ gia tốc khả thi $V_d$, mô phỏng quỹ đạo trong `1.2 s` (`6` bước), loại mọi quỹ đạo có khoảng hở `< 0.30 m`, rồi chấm điểm:

$$\text{Score} = w_\alpha \cdot \text{Heading} + w_\beta \cdot \text{Clearance} + w_\gamma \cdot \text{Velocity} + w_\delta \cdot \text{RightHand}$$

Điểm khác biệt của robot omni so với xe vi sai là góc thân $\theta$ có thể lệch hướng đi thực tế. Vì vậy quy tắc né phải (Right-Hand Rule) được chiếu lên vector bên phải của hướng `lookahead` chuẩn hóa $(u_x, u_y)$:

$$\vec{r}_{\text{world}} = (u_y, -u_x)$$

Nhờ vậy, hai robot đi ngược chiều luôn né về hai phía đối lập ngoài thực tế, kể cả khi cả hai quay cùng góc $\theta$.

Quyền ưu tiên động khi đối đầu: `DELIVERING_FOOD (3)` > `MOVING_TO_TABLE_ORDER (2)` > các trạng thái khác `(1)`. Khi bằng quyền, hệ thống so sánh ID số tự nhiên qua `robot_id_sort_key` (`R2 < R10`, tránh lỗi so sánh chuỗi `"R10" < "R2"`).

Tầng cuối cùng là `Hard Safety Brake` (`SAFETY_BRAKE_DISTANCE = 0.33 m`), chặn vận tốc hướng vào vật cản cho cả chế độ `Auto` và `Manual`.

## 5. Điều phối đội robot (FSM) và hành vi con người

Mỗi `OmniRobot` hoạt động theo máy trạng thái hữu hạn 9 trạng thái: `IDLE_IN_PARKING`, `MOVING_TO_TABLE_ORDER`, `TAKING_ORDER`, `RETURNING_TO_PICKUP`, `WAITING_PICKUP_SLOT`, `AT_PICKUP_COUNTER`, `DELIVERING_FOOD`, `SERVING_FOOD`, `MANUAL_OVERRIDE`.

Mỗi món ăn (`DishOrder`) đi qua 6 trạng thái: `PENDING_PICKUP`, `ORDER_COLLECTED`, `COOKING`, `READY_FOR_DELIVERY`, `IN_TRANSIT`, `DELIVERED`. Khi tạo đơn từ giao diện, hệ thống giữ món ở `pending_table_orders` cho đến khi cả nhóm khách ngồi đủ ghế (`SEATED_WAITING`) mới tạo `DishOrder` và gọi robot.

Về bãi đỗ, `TaskScheduler` xếp chỗ từ hàng sâu nhất tính từ cạnh cửa (back-to-front row-first) để chừa trống cửa ra vào. Khi slot bị chắn lúc quay về, robot đổi sang slot sâu còn trống thay vì chặn ngay hàng cửa. Khi có đơn mới, bộ chọn ứng viên loại bỏ các robot bị kẹt trong cụm (`start_snapped=True` hoặc `stuck_replan_count > 0`) rồi chọn robot hàng ngoài có đường đi ngắn nhất.

Về phía người đi bộ (`core/people_sim.py`, `core/customer_flow.py`), hệ thống kết hợp lực xã hội (Social Force) có vùng trễ (hysteresis) để chống giật lắc. Khi bị robot chặn quá `1.0 s`, khách tự tính lại đường `A*` vòng sang hướng khác (kéo theo các thành viên cùng nhóm ở gần) hoặc luồn qua khe ghế hẹp, nhưng luôn giữ chặt điều kiện không đi xuyên vào `table.bounds`.

## 6. Phương pháp đánh giá chống data leakage

Khi tối ưu thuật toán bằng benchmark, nếu chỉ đo và tinh chỉnh trên một bản đồ với vài seed cố định thì rất dễ bị quá khớp (*overfitting*): thông số hợp với `vie_restaurant.json` nhưng làm giảm hiệu quả ở bản đồ hoặc kịch bản khác.

`diagnose.py` và `eval_humans.py` tách rõ hai tập:

- Tập Dev (chẩn đoán tìm lỗi): `vie_restaurant.json`, kịch bản `normal`, `seeds = [1, 2, 3]`.
- Tập Held-Out (kiểm chứng tổng quát, không dùng để chỉnh tham số): `default_map.json` và `vie_restaurant.json`, kịch bản `rush_hour`, `seeds = [101, 102, 103]`.

Một thay đổi thuật toán chỉ nên giữ lại khi vượt qua cổng kiểm chứng (`--compare`) với `0` va chạm và không làm tụt giảm tập Held-Out. Ví dụ thực tế trong dự án: thử nghiệm dự đoán quỹ đạo robot khác `0.3–0.6 s` giúp tăng hoàn thành ở tập Dev (`81.1% -> 89.2%`), nhưng làm `stuck` tăng mạnh ở `vie_restaurant.json rush_hour` (`12.67 -> 26.33`) nên đã bị loại bỏ.

## 7. Tối ưu hiệu năng mô phỏng

Các kỹ thuật chính giúp giảm `avg_step_ms` từ `23.80 ms` xuống `10.84 ms` (tải cao điểm `16` robot, `41` người):

- `StaticObstacleIndex` (lưới ô `2.0 m × 2.0 m`, phồng biên `0.40 m`) trong `core/people_sim.py`, giúp truy vấn va chạm tĩnh 1 ô mà không lọt biên.
- Trích sẵn tuple vận tốc robot 1 lần mỗi tick thay vì gọi `getattr` và `cos`/`sin` trong vòng lặp từng người.
- Lọc tầm `4.0 m` bằng NumPy trong `Lidar2D.scan` trước khi raycast.
- Lọc `obs_pts` và `dyn_circles` theo AABB quỹ đạo trong `OmniDWAPlanner`, giữ nguyên độ chính xác `float64` nhưng bỏ cấp phát mảng 4D trung gian.
- Chuyển lưới `occ` sang `bytes` phẳng (`occ.tobytes()`) và `cost_map` sang `list` phẳng trong vòng lặp `A*`/`Dijkstra`.
- Duy trì `_active_orders` $O(N_{\text{active}})$ trong `TaskScheduler` và gom đếm số món mỗi bàn 1 lần mỗi frame trong `SimCanvas.paintEvent`.
