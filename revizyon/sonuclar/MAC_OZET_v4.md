# Mac dördüncü tur — sim/antisim spin (12 desen) ve birleşik senaryo v2

Tarih: 10.12.2026 06:10. Makine: Selcuk-iMac.local, 8 çekirdek, -w 8.
Betik: revizyon/mac_v4.sh. Birimler: nrad/s (1 nrad/s ≙ 1e-29 e·cm).
Satır sayısı:      216 / 216 (sim/antisim),     1296 / 1296 (birleşik, üç grup).

## (1) Simetrik/antisimetrik spin testi
```
D = ½(f_CW − f_CCW), nrad/s; σ_d = 0, polarite +, kaçıklık 10 μm rms; yörünge: CCW, rms μm (x / y)
  ss      n=12  D = [18.31, 5.17, -0.87, 13.04, -8.12, -11.11, -8.99, -6.63, 18.85, -8.31, 15.68, -5.12]  rms 11.3   kaçıklık 6.74/6.71  yörünge 11.1/12.6
  aa      n=12  D = [-21.38, 39.96, 30.92, 6.42, 19.88, -14.08, 24.04, 2.0, 39.88, 4.18, 11.79, -13.31]  rms 22.6   kaçıklık 6.72/7.26  yörünge 52.8/67.1
  r1_tam  n=12  D = [16.33, 5.87, -6.42, -2.4, -6.79, -20.37, 1.21, -2.08, 1.54, -4.98, 3.43, 0.08]  rms 8.44   kaçıklık 4.27/4.20  yörünge 1.3/1.6
  r2_tam  n=12  D = [-0.02, -0.1, 0.04, -0.1, -0.12, -0.05, -0.08, 0.12, -0.1, 0.06, 0.01, 0.01]  rms 0.0791   kaçıklık 1.57/1.79  yörünge 1.1/1.4
  r1_ss   n=12  D = [-1.86, 9.08, -7.11, 10.91, -1.59, -27.28, 21.36, 9.84, -4.82, -4.8, -2.83, -1.02]  rms 11.6   kaçıklık 3.84/3.78  yörünge 6.7/8.5
  r1_aa   n=12  D = [0.54, -0.06, -0.01, -0.1, -0.32, -0.16, -0.65, 0.09, 0.14, -0.26, 0.39, 0.15]  rms 0.307   kaçıklık 1.85/1.83  yörünge 6.7/8.5
  sa      n=12  D = [-58.84, -127.21, 35.61, -37.71, 19.75, 19.18, -32.75, -14.81, 52.95, 21.57, 7.29, -31.81]  rms 48.9   kaçıklık 6.74/7.26  yörünge 11.1/67.1
  as      n=12  D = [-3.75, -8.4, 183.99, -41.33, -68.72, -80.85, 17.64, 64.78, -12.5, 181.28, 107.86, 150.83]  rms 99.5   kaçıklık 6.72/6.71  yörünge 52.8/12.6
  tam     n=12  D = [-65.67, -90.48, 249.68, -59.58, -37.4, -86.92, -0.14, 45.36, 99.21, 198.73, 142.61, 100.7]  rms 119   kaçıklık 9.54/9.93  yörünge 53.1/68.0
Bilineerlik: D(tam) − [D(ss)+D(sa)+D(as)+D(aa)] = [-0.004, -0.008, 0.024, -0.005, -0.186, -0.072, -0.09, 0.021, 0.034, 0.022, -0.023, 0.105]
Spin oranı D(ss)/D(aa) rms = 0.5009   yörünge çarpımı oranı (x·y) ss/aa = 0.0460   → dengesizlik (spin/yörünge) = 10.88  (≫1: simetrik spinde güçlü = v1)
  dengesizlik, desenler üzerinden bootstrap %16–84: 9.07–13.17  (n = 12)
  r1_tam  |D| medyan 4.21  maks 20.4  hedef-üstü 11/12
  r2_tam  |D| medyan 0.0656  maks 0.124  hedef-üstü 0/12
  r1_ss   |D| medyan 5.97  maks 27.3  hedef-üstü 12/12
  r1_aa   |D| medyan 0.157  maks 0.652  hedef-üstü 0/12
```

## (2) Birleşik senaryo v2
```
D̄ = ½(D₊ + D₋), D = ½(f_CW − f_CCW), nrad/s (1 nrad/s ≙ 1e-29 e·cm). Üçlü: ¼[D(+) + 2D(−) + D(+)] (sıra etkisi söner).
rastgele: üçlüden üçlüye rms (çift başına; deney sonunda ÷√N, N = 4e4); yanlılık: desen başına gün ortalaması ± std. hata; sıra: ½[D̄(+,−) − D̄(−,+)] ortalaması.
[cekirdek] σ_d=1e-05 izleyici=A r_i=1e-08: desen 4, üçlü 24 | rastgele rms 43.9 (deney sonu 0.22) | |D̄| medyan 32 maks 97.4 hedef-üstü 24 | yanlılık -0.215 ± 7.2 | sıra -0.266 (rms 28)
      desen başına gün ort. ± s.h.: 0: -16.7±14, 1: +6.49±13, 2: +16.1±28, 3: -6.77±16
[cekirdek] σ_d=1e-05 izleyici=B r_i=1e-08: desen 4, üçlü 24 | rastgele rms 3.67 (deney sonu 0.018) | |D̄| medyan 2.6 maks 7.97 hedef-üstü 16 | yanlılık +1.18 ± 0.55 | sıra +0.352 (rms 4.13)
      desen başına gün ort. ± s.h.: 0: +1.09±1.2, 1: +0.145±1.9, 2: +2.73±1.8, 3: +0.744±0.83
[cekirdek] σ_d=1e-05 izleyici=C r_i=1e-08: desen 4, üçlü 24 | rastgele rms 4.24 (deney sonu 0.021) | |D̄| medyan 2.06 maks 13.9 hedef-üstü 20 | yanlılık +1.03 ± 0.62 | sıra +0.0073 (rms 3.73)
      desen başına gün ort. ± s.h.: 0: +2.42±2.6, 1: +1.66±2.2, 2: -0.342±0.92, 3: +0.368±0.55
[stres] σ_d=1e-05 izleyici=A r_i=1e-07: desen 4, üçlü 24 | rastgele rms 42.7 (deney sonu 0.21) | |D̄| medyan 32.8 maks 91.3 hedef-üstü 24 | yanlılık +0.34 ± 6.6 | sıra +0.593 (rms 28.6)
      desen başına gün ort. ± s.h.: 0: -14.6±14, 1: +6.04±12, 2: +15.7±27, 3: -5.81±17
[stres] σ_d=1e-05 izleyici=C r_i=1e-07: desen 4, üçlü 24 | rastgele rms 4.03 (deney sonu 0.02) | |D̄| medyan 2.07 maks 11.9 hedef-üstü 22 | yanlılık +1.31 ± 0.52 | sıra +0.25 (rms 4.55)
      desen başına gün ort. ± s.h.: 0: +2.82±2.2, 1: +0.805±2.1, 2: +0.547±0.91, 3: +1.05±0.86
[sigma] σ_d=1e-06 izleyici=A r_i=1e-08: desen 4, üçlü 24 | rastgele rms 4.37 (deney sonu 0.022) | |D̄| medyan 2.65 maks 12.1 hedef-üstü 18 | yanlılık +0.305 ± 0.67 | sıra +0.213 (rms 3.64)
      desen başına gün ort. ± s.h.: 0: -1.18±1.4, 1: +0.0372±1.2, 2: +2.07±2.8, 3: +0.296±1.6
[sigma] σ_d=1e-06 izleyici=C r_i=1e-08: desen 4, üçlü 24 | rastgele rms 0.43 (deney sonu 0.0022) | |D̄| medyan 0.229 maks 1.4 hedef-üstü 1 | yanlılık +0.0994 ± 0.057 | sıra -0.0163 (rms 0.382)
      desen başına gün ort. ± s.h.: 0: +0.246±0.26, 1: +0.131±0.23, 2: -0.0137±0.086, 3: +0.0342±0.069
[sigma] σ_d=3e-05 izleyici=A r_i=1e-08: desen 4, üçlü 24 | rastgele rms 132 (deney sonu 0.66) | |D̄| medyan 97.7 maks 286 hedef-üstü 24 | yanlılık -1.27 ± 22 | sıra -1.39 (rms 83.1)
      desen başına gün ort. ± s.h.: 0: -50.9±42, 1: +21.3±38, 2: +47±86, 3: -22.5±49
[sigma] σ_d=3e-05 izleyici=C r_i=1e-08: desen 4, üçlü 24 | rastgele rms 12.9 (deney sonu 0.064) | |D̄| medyan 5.74 maks 41.6 hedef-üstü 22 | yanlılık +3.17 ± 2 | sıra -0.0104 (rms 11.2)
      desen başına gün ort. ± s.h.: 0: +7.39±7.8, 1: +5.48±6.5, 2: -1.37±2.7, 3: +1.2±1.8
```

Hata/uyarı satırları (mac_v4.log):
rastgele: üçlüden üçlüye rms (çift başına; deney sonunda ÷√N, N = 4e4); yanlılık: desen başına gün ortalaması ± std. hata; sıra: ½[D̄(+,−) − D̄(−,+)] ortalaması.
rastgele: üçlüden üçlüye rms (çift başına; deney sonunda ÷√N, N = 4e4); yanlılık: desen başına gün ortalaması ± std. hata; sıra: ½[D̄(+,−) − D̄(−,+)] ortalaması.
rastgele: üçlüden üçlüye rms (çift başına; deney sonunda ÷√N, N = 4e4); yanlılık: desen başına gün ortalaması ± std. hata; sıra: ½[D̄(+,−) − D̄(−,+)] ortalaması.
