# Phần Mở Rộng Đồ Án II — Mạng Lưới 5 Nút Giao 4 Tầng 3D (Tâm Ngã Tư Vọng, Hà Nội)

> **Cam kết cách ly tuyệt đối:** Toàn bộ mã nguồn, dữ liệu OSM, ảnh nền vệ tinh, cấu hình mô phỏng và trình xem WebGL 3D của phần Mở rộng nằm độc lập trong thư mục `extension_ngatuvong/`, **không chỉnh sửa hay tác động** tới bất kỳ tệp nào của Đồ án chính (`net/`, `scenarios/`, `controllers/`, `env/`, `models/`, `results/`, `tests/`, `latex/`).

---

## 1. Tổng Quan Mạng Lưới 5 Nút Giao 4 Tầng (Tỷ Lệ 1:1 Theo Tọa Độ Thực Tế)

Mô hình được nâng cấp từ 1 nút giao đơn lẻ lên **mạng lưới đô thị liên thông gồm 5 nút giao chính** xoay quanh tâm **Ngã tư Vọng (`20.99780°N, 105.84130°E`, UTM Zone 48N WGS84)** trên phạm vi **`~2,6 km (Đông–Tây) × 3,4 km (Bắc–Nam)`** (ảnh vệ tinh phủ `2,87 km × 3,67 km`):

| Vị trí (Tâm nhìn về Trường Chinh) | Nút giao & Tọa độ OSM | Khoảng cách từ tâm | Tầng cao độ (`z`) & Thông số công khai + OSM | Tổ chức giao thông thực tế |
| :--- | :--- | :---: | :--- | :--- |
| **Tâm** | **Ngã tư Vọng** (Đại La – Giải Phóng – Trường Chinh)<br>`(20.99780, 105.84130)` | `0 m` | **3 tầng:** Mặt đất + đường sắt (`0.0m`), Cầu vượt Ngã tư Vọng (`+6.0m`, `4` làn `3.5m`, dài `~676m`), Vành đai 2 trên cao (`+14.0m`, `4` làn `3.75m`, `80 km/h`) + `4` cầu dẫn `6.0m/làn` | `TLS_NGATUVONG` chu kỳ `160s` tích hợp RTOR `'s'` + xả khoang gầm cầu chống khóa nút. |
| **Phía trước (Tây)** | **Trường Chinh – Lê Trọng Tấn – Tôn Thất Tùng**<br>`(21.00075, 105.82867)` | `~1.350 m` | **2 tầng:** Mặt đất (`0.0m`) + Vành đai 2 trên cao (`+14.0m`) & `2` nhánh cầu dẫn phía Ngã Tư Sở (`761985292`, `856460789`) | Áp dụng các quan hệ cấm rẽ thực tế từ OSM (`63` turn restrictions toàn mạng), gồm cấm rẽ trái từ Trường Chinh vào Tôn Thất Tùng / Lê Trọng Tấn (đi thẳng quay đầu). |
| **Phía sau (Đông)** | **Đại La – Trần Đại Nghĩa**<br>`(20.99665, 105.84575)` | `~479 m` | **2 tầng:** Mặt đất (`0.0m`, Đại La mở rộng + Trần Đại Nghĩa + Lê Thanh Nghị) + Vành đai 2 trên cao (`+14.0m`) & cầu dẫn Đông | Điều tiết đèn tín hiệu chu pha đồng mức dưới gầm Vành đai 2. |
| **Bên phải (Bắc)** | **Nút giao Kim Liên** (Giải Phóng – Đại Cồ Việt – Lê Duẩn – Xã Đàn)<br>`(21.00770, 105.84142)` | `~1.100 m` | **2 tầng ngầm–mặt đất:** **Hầm chui Kim Liên** (`z = 0.0 ↔ -6.0m`, công khai: dài `644m` = `140m` kín + `405m` hở + `99m` đường dẫn, rộng `18.5m`, `4` làn `3.5m/làn`, tĩnh không `4.7m`, OSM `37862082`/`163843395`) + mặt đất (`0.0m`) + Đường sắt Bắc–Nam | Hầm chui chạy ngầm 2 chiều **Xã Đàn ↔ Đại Cồ Việt** (Vành đai 1); mặt đất điều tiết đèn tín hiệu Giải Phóng – Lê Duẩn – Đại Cồ Việt – Xã Đàn. |
| **Bên trái (Nam)** | **Nút giao Kim Đồng – Giải Phóng – Định Công** (Vành đai 2,5)<br>`(20.98370, 105.84142)` | `~1.568 m` | **2 tầng ngầm–mặt đất:** **Hầm chui Kim Đồng – Giải Phóng** (thông xe kỹ thuật `10/02/2026`; công khai: tổng `890m`, hầm `460m` = `140m` kín + `320m` hở, `4` làn `3.5m/làn`, tĩnh không `4.75m`, OSM `1102892139`/`1102892141`) + mặt đất **ngã tư 4 hướng chuẩn hóa** (Giải Phóng `3` làn/chiều, Kim Đồng & VĐ 2,5 `2` làn/chiều nối thẳng qua Đường sắt Bắc–Nam kèm `2` điểm giao cắt + cụm đèn `TLS_KIMDONG`) | Hầm chui chạy ngầm 2 chiều **Kim Đồng ↔ Định Công**; mặt đất trên hầm nối thẳng 4 hướng điều tiết bằng `TLS_KIMDONG` (`90s`, `32` links) kết hợp nhánh rẽ phải riêng `1` làn. |

### 4 Tầng Cao Độ 3D & Cảnh Quan
- **Tầng 0 (Ngầm, `z = -6.0 m`):** Hầm chui Kim Liên & Hầm chui Kim Đồng (`3.50 m/làn`, `50 km/h`, ô tô + xe máy + xe buýt).
- **Tầng 1 (Mặt đất, `z = 0.0 m`):** Toàn bộ trục Giải Phóng – Lê Duẩn, Trường Chinh – Đại La, Đại Cồ Việt – Xã Đàn, Kim Đồng – Định Công, Tôn Thất Tùng – Lê Trọng Tấn, Trần Đại Nghĩa (`3.20 m/làn`, Sublane `SL2015 --lateral-resolution 0.8`) + **Đường sắt Bắc–Nam** dài `4,83 km` liên tục 2 chiều qua `10` đường ngang có gác chắn (`rail_crossing`).
- **Tầng 2 (Cầu vượt, `z = +5.5 đến +6.0 m`):** Cầu vượt Ngã tư Vọng (`+6.0 m`, `3.50 m/làn`, `60 km/h`) + Cầu vượt Chùa Bộc – Phạm Ngọc Thạch & Cầu vượt Tây Sơn (`+5.5 m` ở góc Tây Bắc) — có **lan can bê tông + tay vịn thép bảo vệ 3D** dọc hai mép cầu.
- **Tầng 3 (Trên cao, `z = +14.0 m`):** Vành đai 2 trên cao (`3.75 m/làn`, `80 km/h`, chỉ ô tô & xe buýt) + `6` nhánh cầu dẫn (`6.00 m/làn`, `60 km/h`) — có **lan can bê tông + tay vịn thép dọc 2 mép và dải phân cách giữa VĐ2** trong WebGL 3D.
- **Cảnh quan 3D:** **`4.774` tòa nhà 3D** (`302` công trình có chiều cao/số tầng thực từ OSM), **`101` trụ cầu bê tông 3D** và **`130` mảnh ảnh vệ tinh Esri zoom 17** ghép thành 1 ảnh chuẩn UTM 48N (sai số chiếu đã kiểm chứng **`0.011 m` = `1.1 cm`**).

---

## 2. Minh Bạch Các Giả Định Kỹ Thuật

1. **Bề rộng làn mặt đất (`3.2 m`):** đồng bộ mô hình Sublane `SL2015` (`--lateral-resolution 0.8`) của Đồ án II.
2. **Đèn tín hiệu 17 cụm nút (`17 tlLogic`):** Nút tâm `TLS_NGATUVONG` dùng chương trình `160s` (`net/tls_ngatuvong_160s.add.xml`); `TLS_KIMDONG` (`90s`, `32` links) và các cụm đèn còn lại trên mạng (gồm Trường Chinh–LTT–TTT, Đại La–Trần Đại Nghĩa, Kim Liên mặt đất và các nút trung gian) sử dụng chương trình chu pha tĩnh không xung đột sinh từ `netconvert` kết hợp `63` quan hệ cấm rẽ thực tế từ OSM.
3. **Kịch bản lưu lượng 5 nút mật độ cao (`scenarios/ngatuvong_demo.rou.xml`, `scale=0.675`, +50% so với bản gốc):** `55` luồng O–D phủ đủ 4 tầng và 5 nút giao (gồm cả 2 luồng mặt đất đi thẳng trên đỉnh Hầm Kim Đồng) theo cơ cấu hỗn hợp Đồ án II (**70% xe máy / 25% ô tô / 5% xe buýt** mặt đất; **92% ô tô / 8% xe buýt** VĐ2; **55% xe máy / 40% ô tô / 5% xe buýt** cầu vượt & hầm chui) kèm `6` đoàn tàu Thống Nhất 2 chiều cách nhau `340s` trên tuyến `4,83 km`.

---

## 3. Hướng Dẫn Chạy & Tái Lập

Mọi lệnh chạy từ thư mục gốc `C:\DATA\01_Projects\da2\turn-3`:

```powershell
# 1. (Khuyên dùng) Mở trình xem Web 3D (Three.js/WebGL offline — dữ liệu thật từ SUMO)
#    Phím 1-7 = Chuyển nhanh giữa 5 nút giao | Phím X = Xuyên hầm (-6m) | Chuột trái = Xoay | Phải = Pan | Lăn = Zoom
python extension_ngatuvong/run_viewer3d.py

# 2. Mở SUMO-GUI 2D phủ ảnh vệ tinh thực tế 1:1 (tự chạy từ warm-start t=100s)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d

# 3. Mở SUMO-GUI 3D OpenSceneGraph gốc
python extension_ngatuvong/run_ngatuvong_gui.py --mode 3d

# 4. Mở SUMO-GUI 2D nền sạch (không ảnh vệ tinh)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d --no-bg

# 5. Chạy kiểm định không giao diện (1.800 giây toàn mạng 5 nút giao)
python extension_ngatuvong/run_ngatuvong_gui.py --headless --end 1800
```

### Tái lập toàn bộ pipeline từ đầu (khi cần)

```powershell
python extension_ngatuvong/build_ngatuvong_network.py
python extension_ngatuvong/fetch_satellite_tiles.py
python extension_ngatuvong/generate_traffic.py --duration 1800 --scale 0.675 --seed 42
python extension_ngatuvong/run_ngatuvong_gui.py --presets-only
python extension_ngatuvong/export_viewer_data.py --start 100 --end 360
```

---

## 4. Kết Quả Kiểm Định Tự Động (Đã Xác Minh — Mức Tải +50%)

- **Kiểm định mô phỏng SUMO không giao diện (`t = 100..1.800 s`, cửa sổ `1.700 s`, Eclipse SUMO 1.28.0, `SL2015 --lateral-resolution 0.8`, `results_verify_stats.xml`):**
  - Tổng phương tiện nhập mạng: **`6.944 / 6.947` (`99,96%`)** (`waiting = 1`, `departDelay = 0,66 s` — **không tràn mạng**), gồm **`6` đoàn tàu Thống Nhất 2 chiều** chạy xuyên `4,83 km`.
  - Hoàn tất trong cửa sổ `1.700 s`: **`4.428` chuyến**, quãng đường TB **`2.955,54 m`**, tốc độ TB **`10,50 m/s` (`~37,8 km/h`)**, thời gian di chuyển TB **`338,42 s`**, thời gian chờ TB **`98,42 s`**.
  - An toàn & ổn định: **`0` emergency stops**, **`0` wrong-lane teleports**, **`8` teleport cục bộ** (`7` jam, `1` yield) và **`2` cảnh báo va chạm** (`collision.action=warn`) ở mật độ cao.
- **Kiểm định cách ly tuyệt đối với Đồ án chính:** toàn bộ **`99/99` bài kiểm thử `pytest`** của đồ án chính (`3x3` & `5x3`) chạy qua **100% không lỗi**.
