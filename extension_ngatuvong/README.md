# Phần Mở Rộng Đồ Án II — Mô Phỏng SUMO 3D 3 Tầng Nút Giao Ngã Tư Vọng (Đại La – Giải Phóng – Trường Chinh)

> **Cam kết cách ly tuyệt đối:** Toàn bộ mã nguồn, dữ liệu OSM, ảnh nền vệ tinh, cấu hình mô phỏng và tài liệu của phần Mở rộng nằm độc lập trong thư mục `extension_ngatuvong/`, **không chỉnh sửa hay tác động** tới bất kỳ tệp nào của Đồ án chính (`net/`, `scenarios/`, `controllers/`, `env/`, `models/`, `results/`, `tests/`, `latex/`).

---

## 1. Tổng Quan Mô Hình 3 Tầng (Tỷ Lệ 1:1 Theo Tọa Độ Thực Tế)

Mô hình được xây dựng theo kiến trúc **Lai (OSM 1:1 + Chuẩn hóa kỹ thuật + Cao độ 3D + Tòa nhà 3D + Nền vệ tinh)** trên phạm vi **~1,6 km (Đông–Tây) × 1,2 km (Bắc–Nam)** xoay quanh tâm Ngã tư Vọng (`20.99780°N, 105.84130°E`, hệ chiếu UTM Zone 48N WGS84):

| Tầng | Hạng mục | Cao độ `z` | Số làn & Bề rộng làn | Nguồn dữ liệu / Quy ước |
| :--- | :--- | :---: | :--- | :--- |
| **Tầng 3** | **Đường Vành đai 2 trên cao** (Trường Chinh – Đại La) | `14.0 m` | `2` làn/chiều (`4` làn tổng), **`3.75 m/làn`** (tốc độ `80 km/h`, chỉ ô tô & xe khách/buýt) | **Thông số thực tế công khai** (mặt cầu `19 m`, thông xe `11/01/2023`, Wikipedia / Báo Nhân Dân / VnExpress) |
| **Tầng 3 ↔ 1** | **4 nhánh cầu dẫn Vành đai 2** (Tây lên/xuống, Đông lên/xuống) | Chuyển tiếp cong mượt `0.0 m ↔ 14.0 m` (~`467–514 m`/nhánh) | `1` làn/nhánh, **`6.0 m/làn`** (tốc độ `60 km/h`, cấm xe máy/thô sơ) | **Thông số thực tế công khai** (mặt cầu dẫn `7 m` = làn `6 m` + dải an toàn `0.5 m × 2`) + đường cong cao độ mượt kỹ thuật |
| **Tầng 2** | **Cầu vượt Ngã tư Vọng** (trục Giải Phóng Bắc–Nam) | Lên/xuống mượt ~`145 m` hai đầu, đỉnh **`6.0 m`** (tổng dài `619–676 m`) | `2` làn/chiều (`4` làn cơ giới), **`3.5 m/làn`** (tốc độ `60 km/h`, cấm đi bộ/xe đạp) | Tổng chiều dài (~`680 m`), bề rộng mặt cầu (`16 m`, đo polygon OSM `15.4–15.9 m`) & `4` làn là **thực tế công khai** (thông xe `10/10/2002`); bề rộng `3.5 m/làn` là **quy ước kỹ thuật** |
| **Tầng 1** | **Mặt đất** (Giải Phóng, Trường Chinh, Đại La, Phố Vọng, Trần Đại Nghĩa, Lê Thanh Nghị, 4 nhánh tách phải) | `0.0 m` | Theo hình học & số làn OSM đã sửa lỗi bất nhất tag; **`3.2 m/làn`** | Hình học, tọa độ & góc giao từ **OpenStreetMap trực tiếp** (đã lọc bỏ các tuyến quy hoạch `construction/proposed` như QL1A 90 m, Metro số 1/8); bề rộng `3.2 m/làn` là **quy ước kỹ thuật** đồng bộ Sublane `SL2015` (`--lateral-resolution 0.8`) của Đồ án II |
| **Tầng 1 (Đường sắt)** | **Đường sắt Bắc–Nam** (sát phía Tây đường Giải Phóng) | `0.0 m` | 1 đường đơn khai thác **2 chiều** qua **4 đường ngang có gác chắn (`rail_crossing`)** | Vị trí đường ray & 4 đường ngang từ **OpenStreetMap trực tiếp**; lịch tàu Thống Nhất `240 s/chuyến` là **kịch bản demo** |
| **Cảnh quan 3D** | **607 tòa nhà 3D + 36 trụ cầu bê tông + 130 mảnh ảnh vệ tinh** | Tòa nhà `9.5–45+ m`, trụ cầu `5.5 m` & `13.4 m`, nền vệ tinh `z = -0.3 m` | Khớp UTM 48N với sai số chiếu đã kiểm chứng **`0.011 m` (`1.1 cm`)** | Footprint & `building:levels`/`height` (43 công trình có độ cao thật trên OSM, phần còn lại gán mặc định theo loại công trình đô thị Hà Nội) + ảnh vệ tinh Esri World Imagery zoom 18 |

---

## 2. Minh Bạch Các Giả Định Kỹ Thuật (Tránh Nhầm Với Số Đo Thực Địa)

Do không có bản vẽ hoàn công CAD hoặc dữ liệu khảo sát đếm xe thực địa, các thông số sau được ghi nhận tường minh là **giả định kỹ thuật** phục vụ mô phỏng Mở rộng Đồ án II:
1. **Bề rộng từng làn mặt đất (`3.2 m`) và cầu vượt Giải Phóng (`3.5 m`):** đồng bộ với mô hình Sublane `SL2015` (`--lateral-resolution 0.8`) của Đồ án II (cho phép tối đa 2 xe máy chạy/xếp hàng song song trên làn mặt đất `3.2 m`).
2. **Chương trình đèn tín hiệu `TLS_NGATUVONG` (`net/tls_ngatuvong_160s.add.xml`):** chu kỳ tổng **`160 giây`** tham chiếu phản ánh thực tế trên VOV Giao thông (~`160 s`, ưu tiên hướng Trường Chinh ↔ Đại La `60 s` xanh, rẽ trái có bảo vệ `25 s`, Giải Phóng mặt đất đi thẳng `30 s`, Giải Phóng rẽ trái `25 s`, chuyển pha vàng `3 s` + đỏ toàn phần `2 s`, tích hợp RTOR `'s'` trên các nhánh rẽ phải).
3. **Kịch bản lưu lượng demo (`scenarios/ngatuvong_demo.rou.xml`):** sử dụng cơ cấu dòng xe hỗn hợp của Đồ án II (**70% xe máy / 25% ô tô / 5% xe buýt** ở mặt đất; **92% ô tô + 8% xe buýt** trên VĐ2 trên cao; **55% xe máy + 40% ô tô + 5% xe buýt** trên Cầu vượt Ngã tư Vọng) kèm đoàn tàu Thống Nhất chạy định kỳ 2 chiều.

---

## 3. Hướng Dẫn Chạy & Tái Lập

Mọi lệnh chạy từ thư mục gốc `C:\DATA\01_Projects\da2\turn-3`:

```powershell
# 1. (Khuyên dùng) Mở trình xem Web 3D (Three.js/WebGL — chạy 100% offline, dữ liệu thật từ SUMO)
#    Lăn chuột = Zoom In/Out | Chuột trái + kéo = Xoay 360° | Chuột phải + kéo = Pan | Phím 1-5 = Góc cam nhanh
python extension_ngatuvong/run_viewer3d.py

# 2. Mở SUMO-GUI 2D phủ ảnh vệ tinh thực tế 1:1 (tự chạy từ warm-start t=100s, thấy xe ngay lập tức)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d

# 3. Mở SUMO-GUI 3D OpenSceneGraph gốc (Chuột giữa kéo = xoay, Chuột phải kéo = zoom, Chuột trái kéo = pan)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 3d

# 4. Mở SUMO-GUI 2D nền sạch (không ảnh vệ tinh)
python extension_ngatuvong/run_ngatuvong_gui.py --mode 2d --no-bg

# 5. Chạy kiểm định không giao diện (1.800 giây, báo cáo va chạm / teleport / thông lượng)
python extension_ngatuvong/run_ngatuvong_gui.py --headless --end 1800
```

### Tái lập toàn bộ pipeline từ đầu (khi cần)

```powershell
python extension_ngatuvong/build_ngatuvong_network.py
python extension_ngatuvong/fetch_satellite_tiles.py
python extension_ngatuvong/generate_traffic.py --duration 1800 --scale 0.55 --seed 42
python extension_ngatuvong/run_ngatuvong_gui.py --presets-only
python extension_ngatuvong/export_viewer_data.py --start 100 --end 420
```

---

## 5. Kết Quả Kiểm Định Tự Động (Đã Xác Minh)

- **Kiểm định mô phỏng SUMO không giao diện (`1.800 giây`, `step-length 1.0s`, `SL2015 --lateral-resolution 0.8`, `scale=0.55`):**
  - Tổng phương tiện nhập mạng: **`3.984 / 3.985`** (`waiting = 0`, gồm **`7` đoàn tàu Thống Nhất 2 chiều** chạy mượt qua 4 đường ngang với `wait = 0.00 s`).
  - Hoàn tất trong `1.800 s`: **`2.568` chuyến**, tốc độ trung bình **`12.37 m/s` (`~44.5 km/h`)**, thời gian chờ TB **`88.32 s`**.
  - An toàn & ổn định: **`0` emergency stops**, **`0` wrong-lane teleports**, **`0` teleports trong suốt `703 giây` đầu (~12 phút demo)**; cả chu kỳ `1.800 s` còn `3` cảnh báo chạm biên nhẹ (`collisions=3`) và `28` teleport cục bộ ở cuối giai đoạn dồn tải cao (chủ yếu ở nhánh xuống VĐ2 nhập vào Trường Chinh khi có tàu hỏa đóng chắn).
- **Kiểm định hình học 3 tầng tại tâm Ngã tư Vọng (`1516, 1173`):**
  - Tầng 1 mặt đất & Đường sắt Bắc–Nam: **`z = 0.00 m`** (`3.20 m/làn`, đường sắt `3.00 m`).
  - Tầng 2 Cầu vượt Ngã tư Vọng (`40–41` đỉnh cong mượt): **`z = 6.00 m`** (`3.50 m/làn`).
  - Tầng 3 Vành đai 2 trên cao: **`z = 14.00 m`** (`3.75 m/làn`), 4 nhánh cầu dẫn `6.00 m` nối mượt `0.00 m ↔ 14.00 m`.
  - Độ lệch chiếu 130 mảnh ảnh vệ tinh Esri zoom 18 so với tọa độ mạng UTM 48N: **`0.011 m` (`1.1 cm`)**.
- **Kiểm định cách ly tuyệt đối với Đồ án gốc:** `git status -s` chỉ hiển thị duy nhất thư mục mới `?? extension_ngatuvong/`, toàn bộ **`97/97` bài kiểm thử `pytest`** của đồ án chính (`3x3` & `5x3`) chạy qua **100% không lỗi**.

---

## 4. Cấu Trúc Thư Mục Độc Lập

```text
extension_ngatuvong/
├── build_ngatuvong_network.py   # Tải/lọc OSM, dựng cao độ 3D 3 tầng, tòa nhà 3D & 36 trụ cầu
├── fetch_satellite_tiles.py     # Tải 130 mảnh ảnh vệ tinh Esri zoom 18 khớp UTM 48N (sai số 1.1cm)
├── generate_traffic.py          # Sinh & kiểm định (duarouter) lưu lượng 3 tầng + tàu hỏa Bắc–Nam
├── run_ngatuvong_gui.py         # Tạo preset 2D/3D OSG, mở SUMO-GUI hoặc chạy kiểm định headless
├── ngatuvong_3d.sumocfg         # Cấu hình mô phỏng SUMO tổng hợp (SL2015, step-length 0.5s)
├── gui_2d_satellite.xml         # Preset hiển thị 2D phủ ảnh vệ tinh 1:1
├── gui_3d_osg.xml               # Preset hiển thị 3D OpenSceneGraph (camera góc Tây Nam nhìn 3 tầng)
├── data/                        # Dữ liệu OSM thô và OSM đã làm sạch
├── bg/                          # 130 mảnh ảnh vệ tinh + bg_decals.xml
├── net/                         # Mạng ngatuvong_3d.net.xml, vehicles, tls_160s, landscape 3D
└── scenarios/                   # Tuyến đường đã kiểm định (ngatuvong_demo.rou.xml)
```
