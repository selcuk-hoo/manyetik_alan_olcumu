# Mac üçüncü tur — başıboş alan testleri

Tarih: 08.12.2026 20:01. Makine: Selcuk-iMac.local, 8 çekirdek, -w 8. Betik: revizyon/mac_v3.sh.
Betik: revizyon/tests/teshis_basibos_alan.py. D = ½(f_CW − f_CCW), D̄ = ½(D₊ + D₋), hedef biriminde (1 = 1e-29 e·cm).
Satır sayısı:      312 / 312 spin,       24 / 24 yörünge.

```
Yörünge doğrulaması (ideal örgü, B_r = 1 nT·cos Nθ): ½[y(+1 nT) − y(−1 nT)] en büyük |.| [μm]
  Lee ve diğ. Tablo III: N=0 → 1.45 (CW ve CCW); N=2 → 6.84 CW / 7.07 CCW (pozitif polarite)
  N=0 polarite + yön +1: 1.544 μm   (alan yokken artık 0.000)
  N=0 polarite + yön -1: 1.545 μm   (alan yokken artık 0.000)
  N=0 polarite − yön +1: 1.545 μm   (alan yokken artık 0.000)
  N=0 polarite − yön -1: 1.544 μm   (alan yokken artık 0.000)
  N=2 polarite + yön +1: 5.891 μm   (alan yokken artık 0.000)
  N=2 polarite + yön -1: 5.683 μm   (alan yokken artık 0.000)
  N=2 polarite − yön +1: 5.785 μm   (alan yokken artık 0.000)
  N=2 polarite − yön -1: 5.669 μm   (alan yokken artık 0.000)

Hedef biriminde (1 = 1e-29 e·cm). D̄ = ½(D₊ + D₋); taban = alan/kusur yokken D̄.
Tek kısım O = ½[D̄(+) − D̄(−)] (alanla/κ ile doğrusal), çift kısım B = ½[D̄(+) + D̄(−)] − taban.
Polariteye bağlı oldukları için İKİSİ DE deneyde YANLILIKTIR (ortalamayla gitmez).

A: kuadrupol içi rastgele alan 1 nT rms, σ_d = 0: n=3  rms O = 0.00819   rms B = 0.0115   O değerleri [0.   0.01 0.01]
A: kuadrupol içi rastgele alan 1 nT rms, σ_d = 1e-05: n=12  rms O = 2.06   rms B = 0.0226   O değerleri [-1.24 -1.05  2.    0.61  0.34  3.55  0.65  0.39 -3.04 -0.87 -4.4  -1.19]
C: düzeltici dönüş kusuru κ = 0.0001, σ_d = 1e-05: n=12  rms O = 0.0543   rms B = 0.0251   O değerleri [ 0.11 -0.05  0.    0.07 -0.02 -0.01  0.02 -0.02 -0.06  0.03 -0.08  0.06]

B: halka boyu B_r = 1 nT, N = 0, σ_d = 0: n=3  rms O = 0.00618   rms B = 0.0198   (taban rms 0.0152)  O değerleri [-0.01  0.   -0.01]
B: halka boyu B_r = 1 nT, N = 0, σ_d = 1e-05: n=6  rms O = 0.231   rms B = 0.0285   (taban rms 0.0233)  O değerleri [ 0.33  0.39  0.2   0.   -0.09 -0.08]
B: halka boyu B_r = 1 nT, N = 2, σ_d = 0: n=3  rms O = 0.0765   rms B = 0.00911   (taban rms 0.0152)  O değerleri [-0.07 -0.11 -0.01]
B: halka boyu B_r = 1 nT, N = 2, σ_d = 1e-05: n=6  rms O = 90.1   rms B = 0.0362   (taban rms 0.0233)  O değerleri [ -89.87 -149.09    6.46  -20.87  -14.83  133.03]
```

Hata/uyarı satırları (mac_v3.log):
