# KICKOFF ĐIỀU PHỐI ĐỘI NHÓM: KHẮC PHỤC TELEMETRY (3.1), THỐNG KÊ (3.2) & ĐA SEED (3.4)

- **Người điều phối**: `teamlead`
- **Thời gian**: 2026-11-26T08:42+07:00
- **Phạm vi**: Thực hiện đầy đủ mục **3.1**, **3.2**, **3.4**; **giữ nguyên 3.3** (không thay đổi/huấn luyện lại `DQN` và không thay đổi `q_learning_trained.npz`).

## Phân công nhiệm vụ
1. **`traffic_env` (3.1 & 3.4)**:
   - Chuẩn hóa tích lũy `in_network_avg_wait_s` (`step_cum_waiting_time`, `step_incoming_vehicle_steps`) và `vehicle_records` từng giây bên trong `_execute_micro_step()` của `env/sumo_env.py` để loại bỏ hoàn toàn độ lệch macro-step `5s` vs `18s`.
   - Bổ sung `ensure_scenario_route_file(scenario, seed)` trong `scenarios/generate_scenarios.py` (giữ nguyên bộ `seed=42` chuẩn tại `scenarios/scenario_*.rou.xml` và sinh các biến thể đa hạt giống cho `seed=101, 202, 303, 404` tại `scenarios/seed_variants/`) kèm đếm `demand_veh_h` thực tế trong cửa sổ 1.000s.
   - Cập nhật `experiments/run_benchmark.py` sử dụng telemetry 1s, biến thể đa seed và ghi nhận `demand_veh_h`, `completion_rate_pct`.
2. **`benchmark_analyst` (3.2 & Thực nghiệm)**:
   - Sửa `analysis/export_tables_and_stats.py`: footnote ANOVA động 100% theo `statistical_tests.json`, xử lý biến hằng số 0 phương sai không xuất `t=inf, d=0.00`, lưu đủ độ chính xác JSON cho `Effective Green Ratio` (`0.835` / `0.836`), đổi nhãn rõ ràng `Improvement vs FT (%)` và cập nhật thảo luận `Survivorship Bias` / `Fairness` / `Throughput`.
   - Chạy lại trọn bộ **100 lượt mô phỏng** (`4 thuật toán x 5 kịch bản x 5 seeds`), cập nhật `analysis/visualize.py` theo nhãn lưu lượng chuẩn xác và tái xuất toàn bộ 10 biểu đồ.
3. **`qa_engineer` & `research_writer`**:
   - Cập nhật test ở `tests/test_benchmark_metrics.py` và chạy `pytest`, `ruff`, `scripts/verify_reproducibility.py`, `scripts/print_quality_report.py`.
   - Đồng bộ toàn bộ số liệu trong `README.md`, `latex/`, `docs/` và biên dịch lại `latex/DoAn.pdf`.
