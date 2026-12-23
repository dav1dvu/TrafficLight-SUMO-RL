# HƯỚNG DẪN SETUP & QUY TRÌNH CHẠY THỰC NGHIỆM CLOUD (100% MIỄN PHÍ — KHÔNG CẦN THẺ QUỐC TẾ)

Tài liệu này hướng dẫn từng bước cụ thể để chạy toàn bộ pipeline nghiên cứu trên **GitHub Actions** và **GitHub Codespaces** (hoàn toàn **miễn phí, không yêu cầu thẻ tín dụng/quốc tế**) theo đúng cấu trúc đồ án:
1. **Bài toán gốc (Chương 3 — Ngã tư `3x3 RTOR`)**: Chọn tín hiệu đèn tốt hơn (`split` hay `symmetric`) bằng `Fixed-Time`, sau đó huấn luyện & đối chứng cả 4 thuật toán (`Fixed-Time`, `Max-Pressure`, `Q-Learning`, `DQN`).
2. **Bài toán chuyển giao thực tế (Chương 4 — Ngã tư `5x3 RTOR`)**: Kế thừa `BEST_SIGNAL_MODE`, siêu tham số và trọng số `32D` từ `3x3` sang `5x3` để đánh giá **Zero-Shot Transfer** và **Fine-Tuned Transfer**.

---

## PHẦN 1: YÊU CẦU & CHUẨN BỊ 1 LẦN DUY NHẤT

### 1.1. Kiểm tra GitHub Repository ở chế độ Public (Miễn phí 100%, không cần thẻ)
- Đảm bảo repository `dav1dvu/TrafficLight-SUMO-RL` đang ở chế độ **Public** (Settings → Danger Zone → Change repository visibility).
- **Quyền lợi miễn phí đi kèm không cần thẻ:**
  - **GitHub Actions (Public Repo):** Không giới hạn phút chạy, `4 vCPUs / 16 GB RAM` mỗi runner, chạy tối đa **20 jobs song song** (`80 vCPUs`), giới hạn tối đa 6 giờ/job.
  - **GitHub Codespaces (Tài khoản cá nhân):** **120 core-hours/tháng** + 15 GB storage (**180 core-hours/tháng** nếu có GitHub Pro / Student Pack). Mặc định `spending limit = $0`, không bao giờ phát sinh phí. Chọn được máy **8-core (32 GB RAM)** hoặc **16-core (64 GB RAM)**.

### 1.2. Đẩy toàn bộ mã nguồn mới nhất lên GitHub
Mở PowerShell tại thư mục gốc dự án (`C:\DATA\01_Projects\da2\turn-1`):

```powershell
python net/build_network.py --topology all
python scenarios/generate_scenarios.py --topology all
pytest -v
git status
git add .
git commit -m "feat: add 3x3 topology, 32D transfer, FD pipeline, Actions training & Codespaces"
git push origin main
```

---

## PHẦN 2: SƠ ĐỒ LUỒNG THỰC THI & THỨ TỰ CHẠY CHUẨN

> **Lưu ý:** Vì mạng `3x3` Mixed Traffic và `FixedTimeController` (Webster 1958) không đổi nên kết quả **Bước 1 (`results/3x3/best_signal_mode.json` $\rightarrow$ `symmetric`) vẫn giữ nguyên hiệu lực**. Bạn chỉ cần chạy lại **4 lượt GitHub Actions** (Bước 2 → Bước 5) rồi chạy Bước 6 (Local) để xuất bảng và 5 biểu đồ cốt lõi.

```text
[Bước 1: Đã hoàn tất] Fixed-Time 3x3 -> results/3x3/best_signal_mode.json (symmetric)
        ▼
[Bước 2: GitHub Actions] train_agents.yml (task=train_3x3, signal_mode=symmetric, agents=all)
        │  Lưu & push models/saved_models/3x3/ và results/3x3/
        ▼
[Bước 3: GitHub Actions] benchmark_matrix.yml (experiment=step2_3x3_all_algos, signal_mode=symmetric)
        │  Lưu results/3x3/
        ▼
[Bước 4: GitHub Actions] train_agents.yml (task=finetune_5x3, signal_mode=symmetric, agents=all)
        │  Lưu & push models/saved_models/5x3_finetuned/ và results/5x3_finetuned/
        ▼
[Bước 5: GitHub Actions] benchmark_matrix.yml (experiment=step3_5x3_transfer_benchmark, signal_mode=symmetric)
        │  Lưu results/5x3_transfer/
        ▼
[Bước 6: Local] Chạy script tổng hợp 2 bảng LaTeX & vẽ 5 biểu đồ cốt lõi (300 DPI)
```

---

### BƯỚC 1 — Chọn chế độ pha đèn trên ngã tư gốc `3x3` (GitHub Actions)
- **Chạy ở đâu:** Trình duyệt → GitHub Repo → tab **Actions** → chọn workflow **`SUMO RL Benchmark Matrix (3x3 & 5x3 Transfer)`** → bấm **Run workflow**.
- **Thông số nhập:**
  - `experiment`: `step1_3x3_fixed_time`
  - `signal_mode`: `split` *(ở bước 1 hệ thống tự động chạy cả `split` và `symmetric`)*
  - `sim_time`: `3600`
- **Thời gian dự kiến:** ~3–5 phút (20 jobs × 4 vCPUs chạy song song).
- **Sau khi xong:**
  1. Vào run vừa xong → mục **Artifacts** → tải `results-step1_3x3_fixed_time-split.zip`.
  2. Giải nén vào thư mục `results/3x3/` của dự án.
  3. Mở file `results/3x3/best_signal_mode.json` và `results/3x3/signal_mode_selection_report.md` để xem kết luận **`BEST_SIGNAL_MODE`** (`split` hoặc `symmetric`).

*(Gọi `<BEST_MODE>` là giá trị `"split"` hoặc `"symmetric"` bạn vừa đọc được từ `best_signal_mode.json`.)*

---

### BƯỚC 2 — Huấn luyện `Q-Learning` & `DQN` trên ngã tư gốc `3x3`
Bạn chọn **1 trong 2 cách** sau (cả hai đều miễn phí 100%, không cần thẻ):

#### Cách A — GitHub Actions (Gọn nhất, không tốn quota Codespaces)
- **Chạy ở đâu:** GitHub Repo → tab **Actions** → chọn workflow **`SUMO RL Cloud Training (3x3 & 5x3 Fine-Tune, Free No-Card)`** → bấm **Run workflow**.
- **Thông số nhập:**
  - `task`: `train_3x3`
  - `signal_mode`: `<BEST_MODE>` (`split` hoặc `symmetric`)
  - `agents`: `all` *(tự mở 2 runner song song: 1 runner train Q-Learning + 1 runner train DQN)*
  - `sim_time`: `3600`
  - `max_episodes`: `0` *(dùng Early Stopping tự động)*
- **Thời gian dự kiến:** ~1,2–1,8 giờ (2 runner chạy song song, tự động lưu checkpoint kể cả khi chạm giới hạn).
- **Sau khi xong:**
  1. Tải Artifact **`models-and-logs-train_3x3-<BEST_MODE>.zip`** và giải nén thẳng vào thư mục gốc dự án (nó sẽ tự đặt file vào `models/saved_models/3x3/` và `results/3x3/`).
  2. Đẩy model lên GitHub để Bước 3 và Bước 4 sử dụng:
     ```powershell
     git add models/saved_models/3x3 results/3x3
     git commit -m "chore: add trained 3x3 RL checkpoints (<BEST_MODE>)"
     git push origin main
     ```

#### Cách B — GitHub Codespaces (Tùy chọn nếu tài khoản hỗ trợ `4-core` / `8-core`)
1. Vào GitHub Repo → bấm nút xanh **`<> Code`** → tab **Codespaces** → bấm dấu `...` → **New with options...**
2. Chọn **Machine type**: **`8-core` (32 GB RAM)** nếu hiển thị, hoặc **`4-core` (16 GB RAM)** (một số tài khoản Free chưa thêm thẻ chỉ mở `2-core`/`4-core`; nếu chỉ có `2-core`/`4-core`, khuyên dùng **Cách A — GitHub Actions** ở trên để chạy 2 runner song song) → bấm **Create codespace**.
3. Chờ ~2–3 phút để `.devcontainer/devcontainer.json` tự động cài `SUMO`, `libsumo`, thư viện Python và build sẵn mạng/kịch bản.
4. Mở terminal trong Codespace và chạy (`$(nproc)` tự khớp số nhân của máy bạn chọn):
   ```bash
   source ~/.bashrc
   python experiments/train_agents.py --topology 3x3 --agent all --signal-mode <BEST_MODE> --workers $(nproc) --sim-time 3600
   ```
5. Đẩy model lên GitHub ngay từ terminal Codespace:
   ```bash
   git add models/saved_models/3x3 results/3x3
   git commit -m "chore: add trained 3x3 RL checkpoints (<BEST_MODE>)"
   git push origin main
   ```
6. **Quan trọng:** Về máy local chạy `git pull origin main`. Nếu chưa chạy tiếp Bước 4 ngay, hãy vào `https://github.com/codespaces` chọn **Delete** (xóa hẳn, không chỉ Stop) để không tốn 15 GB storage miễn phí.

---

### BƯỚC 3 — Benchmark toàn diện 4 thuật toán trên `3x3` (GitHub Actions — Số liệu Chương 3)
- **Chạy ở đâu:** GitHub → **Actions** → **`SUMO RL Benchmark Matrix (3x3 & 5x3 Transfer)`** → **Run workflow**.
- **Thông số nhập:**
  - `experiment`: `step2_3x3_all_algos`
  - `signal_mode`: `<BEST_MODE>` (`split` hoặc `symmetric`)
  - `sim_time`: `3600`
- **Sau khi xong:** Tải Artifact `results-step2_3x3_all_algos-<BEST_MODE>.zip` và giải nén vào `results/3x3/` (kèm `results/figures/`).

---

### BƯỚC 4 — Fine-tune `Q-Learning` & `DQN` sang ngã tư thực tế `5x3`
*(Đảm bảo `models/saved_models/3x3/q_learning_<BEST_MODE>.npz` và `dqn_<BEST_MODE>.pt` đã được `git push` lên GitHub từ Bước 2).*

#### Cách A — GitHub Actions (Gọn nhất)
- **Chạy ở đâu:** GitHub → **Actions** → **`SUMO RL Cloud Training (3x3 & 5x3 Fine-Tune, Free No-Card)`** → **Run workflow**.
- **Thông số nhập:**
  - `task`: `finetune_5x3`
  - `signal_mode`: `<BEST_MODE>` (`split` hoặc `symmetric`)
  - `agents`: `all`
  - `sim_time`: `3600`
  - `max_episodes`: `0`
- **Thời gian dự kiến:** ~0,8–1,5 giờ (2 runner chạy song song).
- **Sau khi xong:** Tải Artifact **`models-and-logs-finetune_5x3-<BEST_MODE>.zip`**, giải nén vào thư mục gốc dự án rồi đẩy lên GitHub:
  ```powershell
  git add models/saved_models/5x3_finetuned results/5x3_finetuned
  git commit -m "chore: add 5x3 fine-tuned RL checkpoints (<BEST_MODE>)"
  git push origin main
  ```

#### Cách B — GitHub Codespaces (`4-core` / `8-core`)
Trong terminal Codespace (đã `git pull` có sẵn `models/saved_models/3x3/`):
```bash
source ~/.bashrc
python experiments/train_agents.py --topology 5x3 --agent all --signal-mode <BEST_MODE> --init-from models/saved_models/3x3 --finetune --workers $(nproc) --sim-time 3600

git add models/saved_models/5x3_finetuned results/5x3_finetuned
git commit -m "chore: add 5x3 fine-tuned RL checkpoints (<BEST_MODE>)"
git push origin main
```
Sau khi `git push` xong, về máy local chạy `git pull origin main` và **Delete** Codespace tại `https://github.com/codespaces`.

---

### BƯỚC 5 — Benchmark Transfer trên `5x3` (GitHub Actions — Số liệu Chương 4)
So sánh 6 cấu hình: `Fixed-Time`, `Max-Pressure`, `Q-Learning (Zero-Shot)`, `Q-Learning (Fine-Tuned)`, `DQN (Zero-Shot)`, `DQN (Fine-Tuned)`.
- **Chạy ở đâu:** GitHub → **Actions** → **`SUMO RL Benchmark Matrix (3x3 & 5x3 Transfer)`** → **Run workflow**.
- **Thông số nhập:**
  - `experiment`: `step3_5x3_transfer_benchmark`
  - `signal_mode`: `<BEST_MODE>` (`split` hoặc `symmetric`)
  - `sim_time`: `3600`
- **Sau khi xong:** Tải Artifact `results-step3_5x3_transfer_benchmark-<BEST_MODE>.zip` và giải nén vào `results/5x3_transfer/` (kèm `results/figures/`).

---

### BƯỚC 6 — Tổng hợp bảng số liệu, kiểm định thống kê & vẽ 5 biểu đồ cốt lõi (Local)
Sau khi giải nén đủ các Artifact về máy, chạy các lệnh sau tại thư mục dự án:

```powershell
# 1. Tổng hợp bảng Markdown, LaTeX (2 bảng: Hiệu năng & Thời gian đèn) & kiểm định thống kê
python analysis/export_tables_and_stats.py --topology 3x3
python analysis/export_tables_and_stats.py --topology 5x3_transfer

# 2. Vẽ lại 5 biểu đồ cốt lõi 300 DPI (fig1..fig5) & đồng bộ sang latex/Hinhve/
python analysis/visualize.py --topology 3x3
python analysis/visualize.py --topology 5x3_transfer
```

---

## PHẦN 3: QUẢN LÝ HẠN MỨC MIỄN PHÍ & XỬ LÝ LỖI THƯỜNG GẶP

### 3.1. Theo dõi hạn mức miễn phí GitHub Codespaces
- Kiểm tra số giờ còn lại tại: `https://github.com/settings/billing/summary` (mục **Codespaces**).
- Ước tính tiêu hao khi dùng **Cách B (Codespaces 8-core)**:
  - Bước 2 (`3x3`, `Q-Learning + DQN`): ~1,5–2 giờ thực tế ≈ **12–16 core-hours**.
  - Bước 4 (`5x3` fine-tune, `Q-Learning + DQN`): ~1–1,5 giờ thực tế ≈ **8–12 core-hours**.
  - Tổng cộng ~**20–28 core-hours** (chỉ chiếm ~20% trong hạn mức **120 core-hours/tháng** miễn phí).
- **Nhắc nhở:** Luôn **Delete** codespace sau khi `git push` xong để giải phóng dung lượng 15 GB miễn phí.

### 3.2. Xử lý lỗi thường gặp
1. **Lỗi `SUMO_HOME not found` hoặc `libsumo` không nạp được:**
   - Trên GitHub Actions & Codespaces: đã tự động cấu hình `SUMO_HOME` từ `python -c "import sumo; print(sumo.SUMO_HOME)"`. Trong Codespace, nếu mở terminal mới chưa nhận biến môi trường, chạy `source ~/.bashrc`.
   - Ở Local Windows: `pip install eclipse-sumo traci sumolib`.
2. **Dung lượng file model (`dqn_*.pt`, `q_learning_*.npz`) khi `git push`:**
   - Mỗi checkpoint `QNetwork(32, 4)` chỉ nặng ~100 KB, mỗi `q_table (864, 4)` chỉ nặng ~15 KB → commit thẳng vào Git không cần Git LFS.
   - **Không commit** thư mục cache tạm (`scenarios/fd/`, `shards_out/`) — chỉ commit `models/saved_models/` và kết quả tổng hợp `results/`.
3. **Job train trên GitHub Actions chạy gần chạm trần 6 giờ:**
   - Workflow `train_agents.yml` đã đặt `timeout-minutes: 340` và upload Artifact với `if: always()` để luôn giữ lại checkpoint tốt nhất đã lưu. Nếu muốn giới hạn cứng thời gian, bạn có thể điền `max_episodes: 100` (hoặc `80`) khi bấm Run workflow.
