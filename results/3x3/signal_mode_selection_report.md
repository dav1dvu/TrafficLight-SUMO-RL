# BAO CAO LUA CHON CHE DO PHA DEN TOT NHAT TREN NGA TU GOC 3x3 RTOR (BUOC 1)

- **Ket luan (`BEST_SIGNAL_MODE`)**: **`symmetric`** (`symmetric_4phase`)
- **So cap ghep doi (scenario x seed)**: `10` cap (20 luot Fixed-Time 3x3)
- **System Avg Wait TB toan cuc**: `split=562.11s` vs `symmetric=371.38s` ($t=-6.8802$, $p=7.225160544577588e-05$, Wilcoxon $p=0.001953125$, Cohen's $d=-2.176$)

## Chi Tiet Theo Kich Ban

| Scenario | Metric | Split (Mean ± Std) | Symmetric (Mean ± Std) | Delta (Sym - Split) | Paired p (t-test) | Wilcoxon p | Cohen's d | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | System Avg Wait (s) | 403.08 ± 26.85 | 131.03 ± 8.20 | -272.06 | 2.2301e-05 | 6.2500e-02 | -10.152 | **symmetric** |
| `normal` | Avg Delay / Time Loss (s) | 292.30 ± 10.15 | 168.60 ± 12.29 | -123.70 | 1.0775e-04 | 6.2500e-02 | -6.821 | **symmetric** |
| `normal` | Throughput (veh/h) | 4479.40 ± 56.75 | 5421.00 ± 22.82 | +941.60 | 8.4709e-06 | 6.2500e-02 | 12.948 | **symmetric** |
| `normal` | Completion Rate (%) | 75.15 ± 1.19 | 90.94 ± 0.74 | +15.79 | 8.2607e-06 | 6.2500e-02 | 13.030 | **symmetric** |
| `peak` | System Avg Wait (s) | 721.13 ± 12.90 | 611.74 ± 13.02 | -109.39 | 1.7829e-06 | 6.2500e-02 | -19.137 | **symmetric** |
| `peak` | Avg Delay / Time Loss (s) | 326.74 ± 5.64 | 328.23 ± 3.70 | +1.49 | 7.3055e-01 | 8.1250e-01 | 0.165 | **split** |
| `peak` | Throughput (veh/h) | 6509.20 ± 11.54 | 7010.80 ± 63.70 | +501.60 | 3.3304e-05 | 6.2500e-02 | 9.177 | **symmetric** |
| `peak` | Completion Rate (%) | 58.66 ± 0.69 | 63.18 ± 0.52 | +4.52 | 2.4873e-05 | 6.2500e-02 | 9.877 | **symmetric** |
