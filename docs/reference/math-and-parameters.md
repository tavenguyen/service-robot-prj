# Tham số & Công thức Toán học (Math & Parameters Reference)

Tài liệu tham chiếu chính xác toàn bộ quy ước hệ tọa độ, phương trình động học, thông số cảm biến, bản đồ lưới và hàm mục tiêu thuật toán.

---

## 1. Hệ tọa độ & Quy đổi Hiển thị

* **Tầng Lõi (`core/`, `*.json`):** Hệ tọa độ Robotics chuẩn — đơn vị mét ($\text{m}$) và radian ($\text{rad}$). Gốc $(0, 0)$ tại góc dưới-trái, $+X$ sang phải, $+Y$ hướng lên trên, $\theta$ tăng ngược chiều kim đồng hồ.
* **Tầng Giao diện (`ui/`):** Tọa độ PyQt5 (gốc trên-trái, $+Y$ hướng xuống), bản đồ chuẩn $W = 20.0\text{m}, H = 14.0\text{m}$, tỉ lệ $S = 50\text{ px/m}$ ($1000 \times 700\text{ px}$):

$$x_{\text{px}} = x \cdot S, \qquad y_{\text{px}} = (H - y) \cdot S, \qquad \theta_{\text{px}} = -\theta$$

---

## 2. Động học OmniRobot 3-DOF

Trạng thái robot $\mathbf{q} = [x, y, \theta]^T$, điều khiển trong Body Frame $\mathbf{u} = [v_{x,\text{body}}, v_{y,\text{body}}, \omega]^T$:

$$\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = \begin{bmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} v_{x,\text{body}} \\ v_{y,\text{body}} \\ \omega \end{bmatrix}$$

| Tham số | Ký hiệu | Giá trị |
| :--- | :--- | :--- |
| Bán kính thân robot | $R$ | $0.25\text{ m}$ |
| Vận tốc tịnh tiến cực đại | $v_{\max}$ | $1.0\text{ m/s}$ ($\sqrt{v_x^2 + v_y^2} \le 1.0$) |
| Gia tốc tịnh tiến cực đại | $a_{\max}$ | $2.0\text{ m/s}^2$ |
| Vận tốc góc cực đại | $\omega_{\max}$ | $1.5\text{ rad/s}$ |
| Gia tốc góc cực đại | $\alpha_{\max}$ | $3.0\text{ rad/s}^2$ |
| Chu kỳ vòng lặp mô phỏng | $\Delta t$ | $0.05\text{ s}$ ($20\text{ Hz}$) |

---

## 3. Cảm biến LiDAR 360° & Bản đồ Lưới

| Thành phần | Thông số | Giá trị |
| :--- | :--- | :--- |
| **LiDAR 360°** | Số tia ($N_{\text{rays}}$) / Bước góc | $120$ tia / $3^\circ$ |
| | Tầm quét tối đa ($R_{\max}$) | $4.0\text{ m}$ |
| | Nhiễu đo (Gaussian) | $\mathcal{N}(0, 0.01^2)\text{ m}$ |
| | Lớp vật cản vật lý | Tường, Bàn & Ghế, `PEOPLE`, `OmniRobot` khác |
| **Global Occupancy Grid** | Kích thước / Độ phân giải | $200 \times 140$ ô / $0.1\text{ m/ô}$ |
| | Bán kính phồng tĩnh ($R_{\text{inflate}}$) | $0.30\text{ m}$ ($3$ ô) |
| **Local Occupancy Grid** | Kích thước cửa sổ quanh robot | $8.0\text{ m} \times 8.0\text{ m}$ ($80 \times 80$ ô, $0.1\text{ m/ô}$) |
| | Giá trị ô | `Occupied = 1`, `Free = 0` |

---

## 4. Quy hoạch Toàn cục (`A*` & `Dijkstra`) & Benchmark Metrics

* **Di chuyển lưới:** 8 hướng; chi phí $g(n)$ chuẩn Euclidean ($1.0$ thẳng, $\sqrt{2}$ chéo).
* **Heuristic $h(n)$:**
  * `A*`: $h(n) = \sqrt{(x_n - x_g)^2 + (y_n - y_g)^2}$.
  * `Dijkstra`: $h(n) = 0$.
* **Benchmark Metrics (theo từng robot được chọn):**
  * `Plan Time`: Thời gian chạy thuật toán tìm đường ($\text{ms}$).
  * `Visited Nodes`: Tổng số ô lưới đã mở rộng ($N$).
  * `Distance`: Tổng quãng đường đã di chuyển thực tế ($\text{m}$).

---

## 5. Quy hoạch Cục bộ (`Omni-DWA`) & Safety Brake

* **Cửa sổ động (Dynamic Window) tại $\Delta t = 0.05\text{s}$:**

$$V_d = \left\{ (v_x, v_y, \omega) \;\middle\vert{}\; v_x \in [v_{x0} - a_{\max}\Delta t,\; v_{x0} + a_{\max}\Delta t],\; v_y \in [v_{y0} - a_{\max}\Delta t,\; v_{y0} + a_{\max}\Delta t],\; \omega \in [\omega_0 - \alpha_{\max}\Delta t,\; \omega_0 + \alpha_{\max}\Delta t] \right\}$$

* **Tích phân dự đoán:** $T_{\text{predict}} = 1.2\text{ s}$ ($6$ bước nhỏ $\delta t = 0.2\text{ s}$).
* **Hàm mục tiêu chuẩn hóa về $[0, 1]$:**

$$G(v_x, v_y, \omega) = \alpha \cdot \text{heading\_score} + \beta \cdot \text{clearance\_score} + \gamma \cdot \text{velocity\_score} + \delta \cdot \text{right\_hand\_bias}$$

| Thành phần | Công thức / Điều kiện |
| :--- | :--- |
| `heading_score` | Độ gần của điểm cuối quỹ đạo tới **Lookahead Waypoint** trên đường dẫn toàn cục |
| `clearance_score` | Khoảng cách nhỏ nhất tới điểm chạm LiDAR (loại bỏ quỹ đạo có khoảng cách $< R + 0.05\text{m} = 0.30\text{m}$) |
| `velocity_score` | $\frac{\sqrt{v_x^2 + v_y^2}}{v_{\max}}$ |
| `right_hand_bias` | Thưởng cho quỹ đạo $v_{y,\text{body}} < 0$ khi có robot khác trong tầm $1.5\text{ m}$ phía trước; điều chỉnh theo ưu tiên (`DELIVERING_FOOD` > `MOVING_TO_TABLE_ORDER` > `RETURNING`) |

* **Ngưỡng Phanh An toàn Cứng (`Hard Safety Brake`):** $d_{\text{safe}} = R + 0.08\text{ m} = 0.33\text{ m}$.
  * `Manual`: Chiếu $\mathbf{v}_{\text{cmd}}$ lên pháp tuyến các điểm LiDAR có $d \le 0.33\text{ m}$ để triệt tiêu thành phần hướng vào vật cản.
  * `Auto`: Dừng tức thời ($v_x = v_y = \omega = 0$) khi vật cản động lọt vào $d \le 0.33\text{ m}$.

---

## 6. Tham số Môi trường & Điều phối

| Tham số | Giá trị |
| :--- | :--- |
| Sức chứa khay trên robot | $3$ khay ($1$ món = $1$ khay) |
| Khoảng cách tâm ô đỗ `parking_zone` | $\ge 2.5 R = 0.65\text{ m}$ |
| Thời gian đếm ngược nhận / giao món | $2.0\text{ s}$ |
| Bán kính kích hoạt ngoại lệ kẹt waypoint | $\le 0.8\text{ m}$ (chờ $> 2.0\text{ s}$), phục vụ nếu cách tâm bàn $\le 1.2\text{ m}$ |
| Bán kính `Person` (`PEOPLE` & khách hàng) | $R = 0.25\text{ m}$ |
| Nhóm khách hàng (`Customer Group Flow`) | Kích thước $1 - \min(\text{số ghế}, 4)$ người/nhóm; staggered spawn $0.6 - 0.9\text{ s}$ |
| Tốc độ đi bộ khách hàng (`ENTERING` / `EXITING`) | $0.5 - 0.8\text{ m/s}$ (quy hoạch A* + local social force nhẹ) |
| Thời gian ăn (`eating_time`) | $8.0 - 15.0\text{ s}$ |
| Khách vãng lai (`Roaming People`, tùy chọn) | $0 - 15$ người, Random Walk $0.4 - 0.6\text{ m/s}$ |
