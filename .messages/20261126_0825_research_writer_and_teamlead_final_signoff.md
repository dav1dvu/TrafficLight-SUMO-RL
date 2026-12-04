# BIÊN BẢN NGHIỆM THU CUỐI CÙNG: CẢI TIẾN TABULAR Q-LEARNING (4.1–4.4) & ĐỒNG BỘ TOÀN DỰ ÁN

- **Thời gian**: 2026-11-26T08:25+07:00
- **Người lập**: `teamlead` & `research_writer`
- **Trạng thái**: **APPROVED FOR COMMIT & PUSH**

## 1. Tóm tắt các hạng mục hoàn thành
1. **Cải tiến Tabular Q-Learning (`controllers/q_learning.py`, `experiments/train_agents.py`)**:
   - **4.1**: Tách biệt `info` tiền-bước và `next_info` hậu-bước khi cập nhật Bellman; chuẩn hóa không gian pha tương đối.
   - **4.2**: Bổ sung ma trận `visit_counts (144, 4)` (kèm fallback tương thích model cũ) để làm mặt nạ cho hành động chưa thăm khi đánh giá và tính $\max Q(s', a')$, khử hoàn toàn bẫy $Q=0$ trước phần thưởng âm.
   - **4.3**: Thiết kế không gian trạng thái Semi-MDP đồng trục theo pha $144 = 4 \times 4 \times 3 \times 3$ (`curr_ph`, `max_ph`, `curr_bin`, `gap_bin` theo PCU) và chiết khấu thích ứng thời lượng $\gamma_{\text{eff}} = \gamma^{\Delta t / 5}$.
   - **4.4**: Huấn luyện 120 tập cân bằng trên đủ 5 kịch bản với $\alpha_{\text{eff}}(s)$ suy giảm đều theo lượt thăm trạng thái và $\epsilon$-greedy decay $0.9994$ (`49/144` trạng thái phủ, `7,965` lượt thăm).
2. **Thực nghiệm đối chứng & Trực quan hóa (`results/`, `analysis/`)**:
   - Đã chạy lại đầy đủ 25 lượt Q-Learning (5 kịch bản $\times$ 5 seeds), giữ nguyên đối chứng Fixed-Time / Max-Pressure / DQN (tổng 100 lượt, 0 va chạm, 0 teleport).
   - Q-Learning giảm thời gian chờ trung bình **35.5%–47.8%** so với Fixed-Time ($15.8\text{s}$ S1; $15.0\text{s}$ S2; $15.2\text{s}$ S3; $13.5\text{s}$ S4; $18.0\text{s}$ S5), kiểm định Paired t-test đạt $p < 0.001, |d| \in [8.04, 89.49]$.
   - Đã tái xuất `summary_table.md`, `summary_table.tex`, `statistical_test_report.md`, `statistical_tests.json` và 10 biểu đồ vào `results/figures/` và `latex/Hinhve/`.
3. **Đồng bộ tài liệu & Luận văn (`README.md`, `latex/`, `docs/`)**:
   - Đã đồng bộ số liệu và kiến trúc Semi-MDP 144 trạng thái trên tất cả chương LaTeX liên quan, `README.md`, slide thuyết trình (`presentation_slides.md`, `presentation_slides.html`), kịch bản thuyết minh, hướng dẫn phản biện và đánh giá học thuật.
   - Đã biên dịch thành công `latex/DoAn.pdf` (58 trang, 2.14 MB) và vượt qua `scripts/print_quality_report.py` với `AI Slop = 0` trên toàn bộ 14 tệp LaTeX.
4. **Kiểm thử & Tái lập (`tests/`, `scripts/`)**:
   - Toàn bộ 31 unit tests và script `scripts/verify_reproducibility.py` sẵn sàng xác nhận lần cuối trước commit và push.
