# Biên Bản Nghiệm Thu & Rà Soát Cuối: Cải Thiện 3.1, 3.2 và 3.4

* **Người ký**: `@teamlead`
* **Phạm vi thực hiện**: Hoàn thiện Telemetry vi mô 1-Hz (`3.1`), Chỉnh logic & định dạng thống kê (`3.2`), Sinh luồng xe đa hạt giống độc lập & cập nhật nhãn kịch bản (`3.4`), giữ nguyên DQN (`3.3` chưa điều chỉnh theo đúng yêu cầu).
* **Ngày**: 2026-11-26

---

## 1. Xác Nhận Kết Quả Triển Khai Kỹ Thuật
1. **Hạng mục 3.1 — Telemetry vi mô 1-Hz (`env/sumo_env.py`, `experiments/run_benchmark.py`)**:
   - Đã di chuyển thu thập `in_network_avg_wait_s` (`step_cum_waiting_time`, `step_incoming_vehicle_steps`) và từng phương tiện (`_micro_vehicle_records`, `get_vehicle_records()`) vào bên trong `_execute_micro_step()` tại tần suất 1 giây.
   - Đã loại bỏ hoàn toàn sai số trọng số `5s` vs `18s` và điểm mù 18 giây trên các xe thoát nhanh: tại S2 Q-Learning, `In-Net Wait` giảm từ `21.3s` (cao bất thường so với `15.0s`) về `16.3s` (nhất quán với `Waiting Time 16.9s`); tại S3, Fixed-Time `18.3s` vs Max-Pressure `11.9s` (`-35.1%`) và DQN `12.2s` (`-32.9%`).
2. **Hạng mục 3.2 — Tính nhất quán Thống kê & Định dạng (`analysis/export_tables_and_stats.py`, `analysis/visualize.py`)**:
   - Đã thay footnote ANOVA cứng bằng `_summarize_anova_footnotes()` sinh động từ `anova_results` và loại bỏ trùng lặp `S1 Throughput`.
   - Đã xử lý an toàn trường hợp hiệu ghép cặp hằng số (`t = N/A (const)`, `Deterministic diff`, không xuất `t = inf` / `d = 0.00`).
   - Đã giữ 4 chữ số thập phân ở JSON `confidence_intervals_95`, `benchmark_summary.csv`, và hiển thị 3 chữ số thập phân ở cột `Eff Green` (`0.835`, `0.837`, `0.839`, `0.852`, `0.892`) khớp chính xác với `Switches`.
   - Đã đổi nhãn `Mean Diff (%)` sang `Improvement vs FT (%)` kèm chú thích quy ước dấu rõ ràng.
3. **Hạng mục 3.4 — Luồng Xe Đa Hạt Giống & Nhãn Kịch Bản (`scenarios/generate_scenarios.py`, `scenarios/seed_variants/`, `experiments/run_benchmark.py`)**:
   - Giữ nguyên 5 tệp chuẩn `seed=42` (`scenarios/scenario_*.rou.xml`) và sinh tự động 20 tệp luồng Poisson độc lập cho 4 hạt giống còn lại (`101, 202, 303, 404`) trong `scenarios/seed_variants/`.
   - Hoàn thành toàn bộ `100/100` lượt chạy mới (`0` va chạm, `0` teleport, tỷ lệ hoàn thành chuyến `94.5% – 100.0%`), cập nhật nhãn định mức (`~600`, `~1,400`, `~2,400`, `80% N-S, 2,000`, `800->3,000`) đồng nhất trên biểu đồ, bảng, báo cáo, `README.md`, `latex/`, `DoAn.pdf` (58 trang) và `docs/`.
4. **Rà Soát Không Vi Phạm Phạm Vi 3.3**:
   - Xác nhận không chỉnh sửa `controllers/dqn.py`, không huấn luyện lại `models/saved_models/dqn_trained.pt` hay `q_learning_trained.npz`.

## 2. Xác Nhận Kiểm Thử & Chất Lượng
- `ruff check --select E9,F` trên toàn bộ mã nguồn Python liên quan: **0 lỗi**.
- `pytest tests/ -v`: **33/33 tests passed**.
- `python scripts/verify_reproducibility.py`: **`[STATUS: SUCCESS]`**.
- `python scripts/print_quality_report.py`: **14/14 chương `Human-written`, `AI Slop = 0`**, tổng `13,267` từ.
