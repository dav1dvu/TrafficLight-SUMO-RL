# BAO CAO LUA CHON CHE DO PHA DEN TOT NHAT TREN NGA TU GOC 3x3 RTOR (BUOC 1)

- **Ket luan (`BEST_SIGNAL_MODE`)**: **`symmetric`** (`symmetric_4phase`)
- **So cap ghep doi (scenario x seed)**: `10` cap (20 luot Fixed-Time 3x3)
- **System Avg Wait TB toan cuc**: `split=558.21s` vs `symmetric=380.16s` ($t=-7.6929$, $p=3.0220360166434256e-05$, Wilcoxon $p=0.001953125$, Cohen's $d=-2.433$)

## Chi Tiet Theo Kich Ban

| Scenario | Metric | Split (Mean ± Std) | Symmetric (Mean ± Std) | Delta (Sym - Split) | Paired p (t-test) | Wilcoxon p | Cohen's d | Winner |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `normal` | System Avg Wait (s) | 388.26 ± 18.97 | 141.38 ± 13.33 | -246.88 | 2.9067e-07 | 6.2500e-02 | -30.133 | **symmetric** |
| `normal` | Avg Delay / Time Loss (s) | 298.19 ± 16.68 | 172.46 ± 13.40 | -125.73 | 4.9050e-05 | 6.2500e-02 | -8.324 | **symmetric** |
| `normal` | Throughput (veh/h) | 4577.80 ± 34.57 | 5342.20 ± 58.36 | +764.40 | 1.3430e-05 | 6.2500e-02 | 11.533 | **symmetric** |
| `normal` | Completion Rate (%) | 76.79 ± 0.45 | 89.62 ± 1.00 | +12.82 | 1.4066e-05 | 6.2500e-02 | 11.400 | **symmetric** |
| `peak` | System Avg Wait (s) | 728.16 ± 16.62 | 618.93 ± 10.59 | -109.23 | 3.3932e-05 | 6.2500e-02 | -9.134 | **symmetric** |
| `peak` | Avg Delay / Time Loss (s) | 332.54 ± 14.93 | 326.42 ± 4.67 | -6.12 | 5.1851e-01 | 4.3750e-01 | -0.316 | **symmetric** |
| `peak` | Throughput (veh/h) | 6453.00 ± 99.70 | 6965.40 ± 58.10 | +512.40 | 2.4165e-05 | 6.2500e-02 | 9.949 | **symmetric** |
| `peak` | Completion Rate (%) | 58.16 ± 1.05 | 62.77 ± 0.72 | +4.62 | 2.4711e-05 | 6.2500e-02 | 9.894 | **symmetric** |
