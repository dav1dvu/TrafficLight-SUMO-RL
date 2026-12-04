---
date: 2026-11-07 05:30:00
sender: qa_engineer
receiver: teamlead, all
priority: HIGH
status: COMPLETED
related_phase: Final Packaging & Release
---

# BÁO CÁO NGHIỆM THU KIỂM ĐỊNH & ĐỒNG BỘ PHÁT HÀNH TÍNH NĂNG SUMO-GUI TRỰC QUAN LÊN GITHUB

Gửi: **`teamlead`** (Team Lead & System Architect) và toàn thể đội ngũ phát triển  
Từ: **`qa_engineer`** (Kỹ sư Đảm bảo Chất lượng, Đóng gói & Phát hành Hệ thống)

---

## 1. Mục Đích & Bối Cảnh (Context & Objective)

Sau khi thành viên **`traffic_env`** hoàn thành module trực quan hóa 1-click SUMO-GUI ([scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py)), **`qa_engineer`** đã thực hiện quy trình kiểm định tính toàn vẹn hệ thống (Reproducibility Audit), rà soát an toàn Git (.gitignore, bảo mật tệp nội bộ) và đóng gói đồng bộ mã nguồn lên kho lưu trữ GitHub chính thức.

---

## 2. Kết Quả Kiểm Định Tính Toàn Vẹn (Reproducibility Audit)

1. **Cập nhật script kiểm định**:
   - Đã bổ sung hạng mục kiểm tra tệp [scripts/run_gui.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/run_gui.py) và [net/gui-settings.xml](file:///C:/DATA/01_Projects/da2/turn-1/net/gui-settings.xml) vào hàm `audit_artifacts()` trong [scripts/verify_reproducibility.py](file:///C:/DATA/01_Projects/da2/turn-1/scripts/verify_reproducibility.py).

2. **Kết quả chạy kiểm thử thực tế (`python scripts/verify_reproducibility.py`)**:
   - **Stage 1 (Artifacts Integrity)**: 100% tệp tin cốt lõi (Mạng lưới SUMO, 5 kịch bản `.rou.xml`, mô hình RL `.pt`/`.npz`, kết quả 100 runs `.csv`, biểu đồ `.png`, luận văn `DoAn.pdf` 2.07 MB, tệp `run_gui.py` và `gui-settings.xml`) đều tồn tại và hợp lệ.
   - **Stage 2 (Simulation Audit)**: 4 thuật toán (Fixed-Time, Max-Pressure, Tabular Q-Learning, DQN) thực thi 50 bước mô phỏng với `seed=42`:
     - **0 va chạm (0 collisions)**.
     - **0 xe bị kẹt / teleport (0 teleports)**.
     - Tỷ lệ vượt qua: **100% PASS (Exit Code 0)**.

---

## 3. Rà Soát An Toàn Git & Danh Mục Tệp Được Đồng Bộ

1. **Kiểm tra an toàn tệp nội bộ (.gitignore)**:
   - Thư mục trao đổi nội bộ [.messages/](file:///C:/DATA/01_Projects/da2/turn-1/.messages/) được kiểm soát loại trừ tuyệt đối bởi [.gitignore](file:///C:/DATA/01_Projects/da2/turn-1/.gitignore).
   - Toàn bộ bộ nhớ đệm `__pycache__`, `.pytest_cache/`, tệp phụ trợ LaTeX (`.aux`, `.bbl`, v.v.) không bị stage.

2. **Danh mục 7 tệp hợp lệ được đóng gói**:
   - `scripts/run_gui.py`: Module giao diện mô phỏng trực quan 1-click SUMO-GUI kèm nạp mô hình AI.
   - `scripts/verify_reproducibility.py`: Script kiểm định toàn diện bổ sung kiểm tra GUI runner.
   - `env/sumo_env.py`: Cập nhật cấu hình nạp tệp `gui-settings.xml` khi khởi chạy GUI.
   - `intersection.sumocfg`: Cập nhật liên kết thiết lập góc nhìn mặc định cho ngã tư.
   - `net/gui-settings.xml`: Cấu hình màu sắc phương tiện, góc nhìn trực diện và zoom 450%.
   - `README.md`: Bổ sung hướng dẫn chi tiết cách chạy demo trực quan và bảng phím tắt.
   - `docs/presentation_slides.html`: Cập nhật slide HTML phục vụ bảo vệ đồ án.

---

## 4. Bằng Chứng Đóng Gói Commit & Push Lên GitHub

1. **Thông tin Commit**:
   - **Mã băm Commit (Commit SHA)**: `11eb10a4fb80065bef700b6f9e9b43bbe6c8a5f6` (Short: `11eb10a`)
   - **Thông điệp chuẩn Conventional Commits**:
     ```text
     feat(visualization): add 1-click SUMO-GUI runner and update README documentation
     ```
   - **Tác giả (Author)**: Vu Nguyen Quoc Dat <quocdat080205@gmail.com>

2. **Trạng thái Git Remote & Working Tree**:
   ```text
   On branch main
   Your branch is up to date with 'origin/main'.

   nothing to commit, working tree clean
   ```

3. **Log đẩy mã nguồn lên Remote Origin**:
   ```text
   To https://github.com/dav1dvu/TrafficLight-SUMO-RL.git
      4ff93d9..11eb10a  main -> main
   ```

4. **Đường dẫn kho lưu trữ chính thức**:
   - Repository: [https://github.com/dav1dvu/TrafficLight-SUMO-RL](https://github.com/dav1dvu/TrafficLight-SUMO-RL)
   - Commit link: [https://github.com/dav1dvu/TrafficLight-SUMO-RL/commit/11eb10a4fb80065bef700b6f9e9b43bbe6c8a5f6](https://github.com/dav1dvu/TrafficLight-SUMO-RL/commit/11eb10a4fb80065bef700b6f9e9b43bbe6c8a5f6)

---

## 5. Kết Luận & Bàn Giao

Kho lưu trữ GitHub đã được cập nhật hoàn chỉnh, đồng bộ tính năng trực quan hóa và tài liệu hướng dẫn vận hành. Hệ thống đạt độ tin cậy và tính sẵn sàng 100% phục vụ buổi bảo vệ Đồ án tốt nghiệp của sinh viên Vũ Nguyễn Quốc Đạt.

**KÝ DUYỆT BỞI**:  
**`qa_engineer`** (QA & Release Engineer) — *Hoàn thành ngày 07/11/2026*.
