# Mac beşinci tur — birleşik senaryo yanlılık ek koşusu

Tarih: 10.12.2026 14:41. Makine: Selcuk-iMac.local, 8 çekirdek, -w 8.
Betik: revizyon/mac_v5.sh, desen 4-19. Birimler: nrad/s (1 nrad/s ≙ 1e-29 e·cm).
Satır sayısı: 0.

```
σ_d = 1e-5, izleyici C (iki demet), r_i = 1e-8. D̄ üçlü = ¼[D(+) + 2D(−) + D(+)], nrad/s.
desen başına gün ort. ± s.h. (üçlü sayısı): 0: +2.42±2.6 (6), 1: +1.66±2.2 (6), 2: -0.342±0.92 (6), 3: +0.368±0.55 (6)
üçlü 24, rastgele rms 4.24 (deney sonu ÷√4e4: 0.021)
yanlılık (bütün desenler, n = 4): +1.03 ± 0.62  → %95 üst sınır |D̄| ≲ 2.3
yanlılık (yalnız tam günler, n = 4): +1.03 ± 0.62  → %95 üst sınır |D̄| ≲ 2.3
bootstrap (desenler üzerinden) %2.5–97.5: +0.013 … +2.04
```

Hata satırları (mac_v5.log):
Traceback (most recent call last):
FileNotFoundError: [Errno 2] No such file or directory: 'sonuclar/birlesik_yanlilik_mac.jsonl'
