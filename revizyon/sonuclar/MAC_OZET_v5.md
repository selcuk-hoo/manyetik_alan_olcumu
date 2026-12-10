# Mac beşinci tur — birleşik senaryo yanlılık ek koşusu

Tarih: 10.12.2026 19:20. Makine: Selcuk-iMac.local, 8 çekirdek, -w 8.
Betik: revizyon/mac_v5.sh yerine elle (mutlak --out; göreli yol hatası nedeniyle), desen 4-19. Birimler: nrad/s (1 nrad/s ≙ 1e-29 e·cm).
Satır sayısı:      576.

```
σ_d = 1e-5, izleyici C (iki demet), r_i = 1e-8. D̄ üçlü = ¼[D(+) + 2D(−) + D(+)], nrad/s.
desen başına gün ort. ± s.h. (üçlü sayısı): 0: +2.42±2.6 (6), 1: +1.66±2.2 (6), 2: -0.342±0.92 (6), 3: +0.368±0.55 (6), 4: -0.853±0.62 (6), 5: +2.84±1.1 (6), 6: -1.45±5 (6), 7: +0.405±0.3 (6), 8: -3.2±0.61 (6), 9: +0.902±2.2 (6), 10: -0.878±1 (6), 11: -1.23±1.4 (6), 12: -0.797±0.63 (6), 13: -0.612±0.45 (6), 14: -0.0291±0.17 (6), 15: +2.09±1.9 (6), 16: -0.688±0.24 (6), 17: -3.65±4 (6), 18: +3.04±2.6 (6), 19: +0.348±1.3 (6)
üçlü 120, rastgele rms 4.72 (deney sonu ÷√4e4: 0.024)
yanlılık (bütün desenler, n = 20): +0.0183 ± 0.4  → %95 üst sınır |D̄| ≲ 0.82
yanlılık (yalnız tam günler, n = 20): +0.0183 ± 0.4  → %95 üst sınır |D̄| ≲ 0.82
bootstrap (desenler üzerinden) %2.5–97.5: -0.774 … +0.799
```

Hata satırları (mac_v5.log):
