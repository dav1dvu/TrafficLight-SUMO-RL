# BAO CAO LUA CHON CHE DO PHA DEN TOT NHAT TREN NGA TU GOC 3x3 RTOR (BUOC 1)

- **Ket luan (`BEST_SIGNAL_MODE`)**: **`symmetric`** (`symmetric_4phase`)
- **So cap ghep doi (scenario x seed)**: `10` cap (20 luot Fixed-Time 3x3)
- **System Avg Wait TB toan cuc**: `split=497.96s` vs `symmetric=327.12s` ($t=-5.9179$, $p=0.00022404225826100523$, Wilcoxon $p=0.001953125$, Cohen's $d=-1.871$)

## Chi Tiet Theo Kich Ban

| Scenario | Metric | Split (Mean ± Std) | Symmetric (Mean ± Std) | Delta (Sym - Split) | Paired p (t-test) | Wilcoxon p | Cohen's d | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | System Avg Wait (s) | 319.57 ± 32.72 | 64.23 ± 16.47 | -255.34 | 3.2773e-05 | 6.2500e-02 | -9.215 | **symmetric** |
| `normal` | Avg Delay / Time Loss (s) | 229.24 ± 10.34 | 77.33 ± 16.55 | -151.91 | 1.4196e-05 | 6.2500e-02 | -11.374 | **symmetric** |
| `normal` | Throughput (veh/h) | 4723.20 ± 54.82 | 5692.40 ± 92.10 | +969.20 | 1.7515e-05 | 6.2500e-02 | 10.788 | **symmetric** |
| `normal` | Completion Rate (%) | 79.24 ± 1.48 | 95.49 ± 1.46 | +16.25 | 1.2777e-05 | 6.2500e-02 | 11.678 | **symmetric** |
| `peak` | System Avg Wait (s) | 676.35 ± 18.53 | 590.01 ± 18.98 | -86.33 | 7.1429e-05 | 6.2500e-02 | -7.570 | **symmetric** |
| `peak` | Avg Delay / Time Loss (s) | 244.12 ± 6.98 | 292.78 ± 8.15 | +48.65 | 7.9253e-04 | 6.2500e-02 | 4.091 | **split** |
| `peak` | Throughput (veh/h) | 6744.40 ± 117.03 | 7108.60 ± 130.77 | +364.20 | 3.0283e-04 | 6.2500e-02 | 5.243 | **symmetric** |
| `peak` | Completion Rate (%) | 60.78 ± 0.72 | 64.06 ± 0.69 | +3.28 | 2.7541e-04 | 6.2500e-02 | 5.372 | **symmetric** |
