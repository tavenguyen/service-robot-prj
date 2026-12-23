# Tài liệu Dự án `restaurant_robot_sim`

Bộ tài liệu kỹ thuật được tổ chức theo chuẩn **Diátaxis Framework** (chia theo 4 nhóm mục đích đọc):

* **[Roadmap Triển khai](roadmap.md)** — Lộ trình 7 giai đoạn (Phase 0 $\rightarrow$ Phase 6), tiến độ hiện tại và tiêu chí hoàn thành từng giai đoạn.

## 1. Explanation (Giải thích Kiến trúc & Thuật toán)
Dành cho người muốn hiểu **tại sao** hệ thống được thiết kế như vậy:
* [Tổng quan Kiến trúc Hệ thống](explanation/architecture-overview.md) — Kiến trúc Không gian Lai, tách tầng `core/`–`ui/` và vòng lặp $20\text{ Hz}$.
* [Điều hướng & Cơ chế An toàn](explanation/navigation-and-safety.md) — OmniRobot 3-DOF, LiDAR 360°, Local Occupancy Grid, A* vs Dijkstra, Omni-DWA, Deadlock Resolution và Safety Brake.
* [Điều phối Đội Robot & Nhà bếp](explanation/fleet-coordination.md) — Nhà bếp 2 vùng, phục vụ 2 pha, giao cuốn chiếu và xử lý tình huống biên.

## 2. Reference (Tài liệu Tham chiếu Kỹ thuật)
Dành cho việc tra cứu chính xác thông số, công thức, trạng thái và schema:
* [Tham số & Công thức Toán học](reference/math-and-parameters.md) — Quy ước tọa độ, phương trình động học, thông số cảm biến, công thức DWA và Benchmark Metrics.
* [Tóm tắt Kiến thức Nền tảng (Phục vụ Báo cáo)](reference/report-theory-summary.md) — Bản tổng hợp gọn hệ tọa độ, LiDAR, A*/Dijkstra, Omni-DWA, FSM, Social Force, chống data leakage và tối ưu hiệu năng.
* [State Machine & Vòng đời Dữ liệu](reference/state-machine-and-api.md) — 9 trạng thái `OmniRobot` (kèm sơ đồ Mermaid) và vòng đời 6 trạng thái `DishOrder`.
* [Chuẩn Dữ liệu JSON](reference/json-schemas.md) — Đặc tả `config/menu.json` (thực đơn 5 nhóm, 26 món Việt Nam) và `config/default_map.json`.
* [Đặc tả Giao diện Người dùng](reference/ui-specification.md) — Đặc tả `map_editor.py`, `main_sim.py`, 6 lớp Debug và bảng điều khiển.

## 3. How-to Guides (Hướng dẫn Tác vụ Cụ thể)
* [Triển khai Hệ thống bằng AI Coding Assistant](how-to/implement-with-ai-prompt.md) — Quy trình các bước và Master Prompt hoàn chỉnh để sinh code `restaurant_robot_sim`.

## 4. Tutorials (Hướng dẫn Thực hành)
* [Danh mục Tutorials](tutorials/README.md) — Khung hướng dẫn thực hành sau khi mã nguồn được tạo.
