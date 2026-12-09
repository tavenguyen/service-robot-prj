# Chuẩn Dữ liệu JSON (JSON Schemas)

Tài liệu tham chiếu cấu trúc dữ liệu giao tiếp giữa `map_editor.py`, `main_sim.py` và thư mục `config/`.

---

## 1. `config/menu.json` — Thực đơn Nhà hàng Truyền thống Việt Nam

Thực đơn gồm **5 nhóm món (`category`)** với **26 mục món ăn & đồ uống**. Trường `prep_time` (đơn vị: giây mô phỏng) được quy đổi theo tỉ lệ nén ($1.0\text{s}$ mô phỏng $\approx 1 - 1.5$ phút thực tế) tương xứng với tốc độ di chuyển $v_{\max} = 1.0\text{ m/s}$ của robot trên bản đồ $20\text{m} \times 14\text{m}$.

| Nhóm (`category`) | Khoảng `prep_time` | Đặc điểm chế biến |
| :--- | :--- | :--- |
| `Tráng miệng & Đồ uống` | `2.0s – 4.5s` | Rót sẵn, pha chế nhanh hoặc múc sẵn |
| `Khai vị & Gỏi` | `5.5s – 9.0s` | Cuốn/trộn tươi cho tới chiên giòn / đổ khuôn |
| `Canh & Món rau` | `5.5s – 10.0s` | Rau chần/xào nhanh cho tới canh nấu/hầm |
| `Món nước, Cơm & Lẩu` | `3.5s – 19.0s` | Cơm xới sẵn, phở/bún trụng nước dùng, đến lẩu nhiều thành phần |
| `Món chính` | `10.0s – 15.5s` | Tôm rang/hấp nhanh đến kho tộ, nướng, hầm mềm hoặc cá chiên nguyên con |

```json
{
  "items": [
    { "id": "goi_cuon", "name": "Gỏi cuốn tôm thịt / Bì cuốn", "category": "Khai vị & Gỏi", "prep_time": 5.5 },
    { "id": "cha_gio", "name": "Chả giò (Nem rán)", "category": "Khai vị & Gỏi", "prep_time": 8.0 },
    { "id": "goi_ngo_sen", "name": "Gỏi ngó sen tôm thịt", "category": "Khai vị & Gỏi", "prep_time": 6.5 },
    { "id": "goi_ga", "name": "Gỏi gà xé phay / Nộm hoa chuối", "category": "Khai vị & Gỏi", "prep_time": 7.0 },
    { "id": "banh_xeo", "name": "Bánh xèo / Bánh khọt", "category": "Khai vị & Gỏi", "prep_time": 9.0 },

    { "id": "ca_kho_to", "name": "Cá kho tộ", "category": "Món chính", "prep_time": 13.5 },
    { "id": "thit_kho_tau", "name": "Thịt kho tàu (Thịt kho hột vịt)", "category": "Món chính", "prep_time": 14.5 },
    { "id": "ga_hap_nuong", "name": "Gà hấp lá chanh / Gà nướng mật ong", "category": "Món chính", "prep_time": 14.0 },
    { "id": "suon_rim_nuong", "name": "Sườn non rim mặn ngọt / Sườn nướng sả ớt", "category": "Món chính", "prep_time": 12.0 },
    { "id": "tom_rang_hap", "name": "Tôm rang thịt ba chỉ / Tôm hấp nước dừa", "category": "Món chính", "prep_time": 10.0 },
    { "id": "cha_ca_tai_tuong", "name": "Chả cá Lã Vọng / Cá tai tượng chiên xù", "category": "Món chính", "prep_time": 15.5 },

    { "id": "canh_chua_ca", "name": "Canh chua cá lóc / cá bông lau", "category": "Canh & Món rau", "prep_time": 9.0 },
    { "id": "canh_cua", "name": "Canh cua rau đay mồng tơi", "category": "Canh & Món rau", "prep_time": 8.0 },
    { "id": "canh_thanh_nhiet", "name": "Canh khổ qua nhồi thịt / Canh bí đao nấu tôm", "category": "Canh & Món rau", "prep_time": 10.0 },
    { "id": "rau_xao_luoc", "name": "Rau muống xào tỏi / Rau luộc chấm kho quẹt", "category": "Canh & Món rau", "prep_time": 5.5 },

    { "id": "com_trang", "name": "Cơm trắng gạo dẻo", "category": "Món nước, Cơm & Lẩu", "prep_time": 3.5 },
    { "id": "com_nieu", "name": "Cơm niêu", "category": "Món nước, Cơm & Lẩu", "prep_time": 8.5 },
    { "id": "pho_bun", "name": "Phở bò / Bún chả / Bún bò Huế", "category": "Món nước, Cơm & Lẩu", "prep_time": 10.5 },
    { "id": "lau_vung_mien", "name": "Lẩu mắm / Lẩu riêu cua bắp bò / Lẩu gà lá é", "category": "Món nước, Cơm & Lẩu", "prep_time": 19.0 },

    { "id": "che_truyen_thong", "name": "Chè truyền thống (hạt sen, trôi nước, đậu xanh, bưởi)", "category": "Tráng miệng & Đồ uống", "prep_time": 4.0 },
    { "id": "trai_cay", "name": "Trái cây theo mùa", "category": "Tráng miệng & Đồ uống", "prep_time": 3.0 },
    { "id": "banh_dan_gian", "name": "Bánh dân gian (bánh da lợn, bánh bò, bánh flan)", "category": "Tráng miệng & Đồ uống", "prep_time": 3.5 },
    { "id": "tra_da", "name": "Trà đá", "category": "Tráng miệng & Đồ uống", "prep_time": 2.0 },
    { "id": "nuoc_dua", "name": "Nước dừa tươi", "category": "Tráng miệng & Đồ uống", "prep_time": 2.5 },
    { "id": "tra_sen_sam_ngam", "name": "Trà sen / Nước sâm / Nước mơ-sấu ngâm", "category": "Tráng miệng & Đồ uống", "prep_time": 3.0 },
    { "id": "ca_phe_phin", "name": "Cà phê phin", "category": "Tráng miệng & Đồ uống", "prep_time": 4.5 }
  ]
}
```

---

## 2. `config/default_map.json` — Bản đồ Nhà hàng

Tất cả tọa độ và kích thước dùng đơn vị **mét ($\text{m}$)** trong hệ tọa độ Robotics chuẩn (gốc dưới-trái).

```json
{
  "width": 20.0,
  "height": 14.0,
  "resolution": 0.1,
  "walls": [
    { "x": 0.0, "y": 0.0, "w": 20.0, "h": 0.2 },
    { "x": 0.0, "y": 13.8, "w": 20.0, "h": 0.2 }
  ],
  "kitchen": {
    "parking_zone": { "x": 0.5, "y": 10.0, "w": 4.0, "h": 3.2 },
    "pickup_waypoints": [
      { "id": "P1", "x": 4.8, "y": 12.2 },
      { "id": "P2", "x": 4.8, "y": 10.8 }
    ]
  },
  "tables": [
    {
      "id": 1,
      "x": 8.0,
      "y": 10.5,
      "w": 1.2,
      "h": 1.2,
      "chairs": [
        { "x": 8.0, "y": 11.3, "r": 0.2 },
        { "x": 8.0, "y": 9.7, "r": 0.2 }
      ],
      "service_waypoint": { "x": 7.0, "y": 10.5 }
    }
  ],
  "entrances": [
    { "id": "E1", "x": 9.2, "y": 0.2, "w": 1.6, "h": 0.8 }
  ]
}
```

* **Ghi chú trường `entrances`:** Danh sách các vùng cổng vào/ra của nhà hàng. Hỗ trợ nhiều cổng (`E1`, `E2`...), trong đó `(x, y)` là tọa độ góc dưới-trái tính bằng mét ($\text{m}$) và `w`, `h` là chiều rộng, chiều cao của vùng cổng.
