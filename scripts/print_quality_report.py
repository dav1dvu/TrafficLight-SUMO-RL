"""Generate Quality Gate Table in Markdown format."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.quality_gate_eval import evaluate_file

files = [
    '0_1_De_tai_TN.tex', '0_1b_Loi_cam_doan.tex', '0_2_Loi_cam_on.tex', '0_3_Tom_tat_noi_dung.tex',
    '0_4_Tom_tat_noi_dung_English.tex', '0_5_Danh_muc_viet_tat.tex', '0_6_Thuat_ngu.tex',
    '1_Gioi_thieu.tex', '2_Khao_sat.tex', '3_Cong_nghe.tex',
    '4_Ket_qua_thuc_nghiem.tex', '5_Giai_phap_dong_gop.tex', '6_Ket_luan.tex',
    'Phu_luc_A.tex', 'Phu_luc_B.tex'
]

print('| Chương / File | Số từ | Số câu | Độ dài câu TB | Thể bị động | AI Slop | VietBinoculars (PPL/X-PPL) | Kết luận Quality Gate |')
print('| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |')
total_w = 0
for f in files:
    path = os.path.join('latex/Chuong', f)
    res = evaluate_file(path)
    total_w += res['total_words']
    print(f"| `{res['file']}` | {res['total_words']} | {res['num_sentences']} | {res['avg_sentence_len']} từ/câu | {res['passives']} | {res['buzzwords']} | {res['viet_binoculars_score']} | **{res['verdict']}** |")

print(f'\nTổng số từ toàn đồ án: {total_w:,} từ')
