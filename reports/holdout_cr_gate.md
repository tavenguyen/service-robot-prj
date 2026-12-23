## Generalization Gate (Baseline vs Candidate)

| Cấu hình | Hoàn thành (Δ) | Stuck TB (Δ) | Va chạm | Trạng thái |
| :--- | :---: | :---: | :---: | :---: |
| `default_map.json`, `rush_hour`, R=8 | 100.0% → 100.0% (+0.0%) | 4.67 → 4.67 (+0.00) | 0 | NEUTRAL |
| `vie_restaurant.json`, `rush_hour`, R=8 | 59.1% → 63.5% (+4.4%) | 12.33 → 16.67 (+4.34) | 0 | **OVERFIT WARNING / REGRESSION** |

**Kết luận:** REJECT (1 cấu hình tụt giảm / nguy cơ overfit).
