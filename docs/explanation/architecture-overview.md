# Tổng quan Kiến trúc Hệ thống (Architecture Overview)

Tài liệu này giải thích **tư duy thiết kế** đằng sau hệ thống mô phỏng đa robot phục vụ nhà hàng (`restaurant_robot_sim`), lý do tách ứng dụng và cách tổ chức không gian lai.

> Để tra cứu thông số cụ thể, xem thêm [Tham số & Công thức Toán học](../reference/math-and-parameters.md) và [Đặc tả Giao diện](../reference/ui-specification.md).

---

## 1. Tại sao chọn Kiến trúc Không gian Lai (Hybrid Spatial Architecture)?

Bài toán điều hướng robot tự hành trong nhà hàng có hai yêu cầu trái ngược nhau:
1. **Quy hoạch toàn cục (Global Planning)** cần tìm đường nhanh qua mê cung bàn ghế tĩnh trên bản đồ lớn ($20\text{m} \times 14\text{m}$). Nếu chạy trực tiếp trên không gian liên tục, chi phí tìm kiếm sẽ rất cao.
2. **Điều khiển động học & Cảm biến (Control & Sensing)** cần độ mượt vật lý theo thời gian thực ($20\text{ Hz}$) để robot trượt ngang, xoay góc chính xác và tránh va chạm người đi bộ.

**Giải pháp Hybrid Spatial Architecture** kết hợp cả hai:
* **Không gian rời rạc (Grid Space — $0.1\text{m/ô}$):** Dùng cho bản đồ chiếm dụng toàn cục (`Global Static Occupancy Grid`) để chạy `A*` và `Dijkstra` nhanh chóng, đồng thời dùng cho bản đồ cục bộ (`Local Occupancy Grid` $8.0\text{m} \times 8.0\text{m}$) trực quan hóa dữ liệu LiDAR.
* **Không gian liên tục (Continuous Space — mét & radian):** Dùng cho động học `OmniRobot`, quét tia `LiDAR 360°`, tối ưu vận tốc `Omni-DWA`, chuyển động Random Walk của `PEOPLE` và lớp phanh an toàn `Safety Brake`.

---

## 2. Tách biệt hai ứng dụng & Tách tầng `core/` – `ui/`

Hệ thống được chia thành **hai ứng dụng PyQt5 độc lập** giao tiếp qua chuẩn dữ liệu JSON:

```text
restaurant_robot_sim/
├── config/
│   ├── menu.json               # Danh mục 26 món ăn truyền thống & thời gian nấu
│   └── default_map.json        # Bản đồ nhà hàng chuẩn xuất từ Map Editor
├── core/                       # Tầng lõi: Thuật toán & Vật lý (tọa độ Robotics chuẩn)
│   ├── models.py               # Data classes & Enum trạng thái
│   ├── occupancy_grid.py       # Global Static Grid & Local Occupancy Grid
│   ├── global_planners.py      # A* và Dijkstra + Benchmark Metrics
│   ├── lidar.py                # Cảm biến LiDAR 360° raycasting
│   ├── omni_robot.py           # Động học 3-DOF, Manual Body Frame & Safety Brake
│   ├── dwa_planner.py          # Omni-DWA & Deadlock Resolution
│   └── task_scheduler.py       # Điều phối 2 pha, bếp nấu, Nearest Neighbor
├── ui/                         # Tầng giao diện: PyQt5 (tọa độ Pixel)
│   ├── sim_canvas.py           # Vẽ bản đồ, quy đổi tọa độ & 6 lớp Debug
│   ├── order_dialog.py         # Popup chọn món theo nhóm / Random món
│   └── control_panel.py        # Quản lý đội Robot, Metrics, Bảng Order, Kịch bản
├── map_editor.py               # Ứng dụng 1: Thiết kế bản đồ nhà hàng (.json)
└── main_sim.py                 # Ứng dụng 2: Mô phỏng vận hành thời gian thực
```

### Lợi ích của việc tách biệt
* **Tái sử dụng bản đồ:** `map_editor.py` tạo ra `default_map.json` độc lập, giúp thay đổi bố cục bàn ghế/bếp mà không cần sửa code mô phỏng.
* **Tách bạch hệ tọa độ:** Toàn bộ `core/` và `*.json` dùng hệ tọa độ Robotics chuẩn (gốc dưới-trái, $+Y$ hướng lên, đơn vị mét/radian). Lớp `ui/` chịu trách nhiệm quy đổi sang tọa độ màn hình PyQt5 (gốc trên-trái, $+Y$ hướng xuống, tỉ lệ $50\text{ px/m}$), giúp thuật toán không bị phụ thuộc vào kích thước cửa sổ hiển thị.
* **Vòng lặp thời gian thực nhất quán:** `main_sim.py` vận hành qua `QTimer` ở tần số $20\text{ Hz}$ ($\Delta t = 0.05\text{s}$), đảm bảo đồng bộ giữa tích phân động học, quét LiDAR, DWA và đếm ngược thời gian nấu/giao món.
