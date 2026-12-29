# BAO CAO LUA CHON CHE DO PHA DEN TOT NHAT TREN NGA TU GOC 3x3 RTOR (BUOC 1)

- **Ket luan (`BEST_SIGNAL_MODE`)**: **`symmetric`** (`symmetric_4phase`)
- **So cap ghep doi (scenario x seed)**: `10` cap (20 luot Fixed-Time 3x3)
- **System Avg Wait TB toan cuc**: `split=403.57s` vs `symmetric=169.62s` ($t=-24.8564$, $p=1.3250216012667691e-09$, Wilcoxon $p=0.001953125$, Cohen's $d=-7.86$)

## Chi Tiet Theo Kich Ban

| Scenario | Metric | Split (Mean ± Std) | Symmetric (Mean ± Std) | Delta (Sym - Split) | Paired p (t-test) | Wilcoxon p | Cohen's d | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | System Avg Wait (s) | 319.57 ± 32.72 | 64.23 ± 16.47 | -255.34 | 3.2773e-05 | 6.2500e-02 | -9.215 | **symmetric** |
| `normal` | Avg Delay / Time Loss (s) | 229.24 ± 10.34 | 77.33 ± 16.55 | -151.91 | 1.4196e-05 | 6.2500e-02 | -11.374 | **symmetric** |
| `normal` | Throughput (veh/h) | 4723.20 ± 54.82 | 5692.40 ± 92.10 | +969.20 | 1.7515e-05 | 6.2500e-02 | 10.788 | **symmetric** |
| `normal` | Completion Rate (%) | 79.24 ± 1.48 | 95.49 ± 1.46 | +16.25 | 1.2777e-05 | 6.2500e-02 | 11.678 | **symmetric** |
| `peak` | System Avg Wait (s) | 487.57 ± 28.59 | 275.02 ± 30.69 | -212.56 | 7.7297e-07 | 6.2500e-02 | -23.591 | **symmetric** |
| `peak` | Avg Delay / Time Loss (s) | 247.61 ± 7.35 | 196.90 ± 6.47 | -50.71 | 2.7834e-05 | 6.2500e-02 | -9.602 | **symmetric** |
| `peak` | Throughput (veh/h) | 5293.20 ± 106.12 | 6126.40 ± 71.55 | +833.20 | 5.3068e-06 | 6.2500e-02 | 14.560 | **symmetric** |
| `peak` | Completion Rate (%) | 70.61 ± 1.54 | 81.72 ± 0.96 | +11.11 | 4.3700e-06 | 6.2500e-02 | 15.287 | **symmetric** |
