# Lee ve diğ., PRAB 29, 094701 (2026) — bizim çalışmamızla karşılaştırma

"Study of systematic effects in the proton EDM experiment with a symmetric-hybrid ring design",
J. Lee, S. Haciomeroglu, H. Huang, F. Meot, W. Morse, Z. Omarov, Y. K. Semertzidis. doi:10.1103/q8j2-k277.
PDF: repo kökünde `Lee_PRAB_29_094701.pdf` (CC BY 4.0). Okuyan: Claude, 2026-12-08.

## Ne yapıyor (BELGELENMİŞ)

- İkinci mertebe sistematik: başıboş radyal alan B_x (ölçüt 1 nT, harmonik N) × halka boyu elektrik kuadrupol
  alanı (k_E ≈ 1.5×10⁻⁴ V/m², Fourier harmonikleri) ve yatay kaçık elektrik sekstupol (k_e ≈ 2×10² V/m³,
  Δx = 100 μm). Mekanizma: ⟨k_E·y_co⟩ → ortalama E_y → düşey spin dönmesi (Denk. 14, 18).
- Yöntem: Hill denkleminden analitik/sayısal kapalı yörünge (β_y = β₀(1 ± 0.5 cos 24φ) yaklaşımı, Denk. 10,
  A8) + birinci mertebe dönme formülü; spin izleme değil. ν_y = 2.245, ν_x = 2.699, R₀ = 95.49 m (bizim
  örgüyle aynı ölçek).
- Sonuç: CW/CCW + polarite çevirme birleşiminde bu arka planlar ~10¹⁵–10¹⁶ kat söner (Şekil 1d, 4).
  Ek simetri: f_CW+ = f_CCW−, f_CCW+ = f_CW− (Denk. 20a,b) — "en önemli sonuç".
- 1 nT B_x için kapalı yörünge (Tablo III): N = 0 → 1.45 μm; N = 2 → 6.84 (CW) / 7.07 (CCW) μm;
  N = 22, 26 → 2.4–2.5 μm. CW–CCW ayrışması ~14 μm.
- Polarite "her dolumda" çevriliyor (§II.B (ii)): sıra +−+−.
- Tablo II (hata bütçesi), ilgili satırlar — hepsi "Subdominant", makalede hesaplanmamış, gerekçe tek kelime:
  Ring tilt/floor motion ~0.1 mm (HLS + orbit control); HV drift/sag ~100 ppm (symmetric design);
  Flip mismatch Δk ≲ 10⁻⁵ (air-core + averaging); BPM offsets (cross-checks); Beam separation ≲ 10 μm
  (BPM monitoring). Kuadrupol kaçıklığı 1–10 μm rms → BBA, < 1 nrad/s.

## Ne yapmıyor (YORUM, tam metin okundu)

- Saptırıcı başına alan (ε) ve roll (φ) hataları yok; elektrik hatalar yalnız halka boyu harmonik k_E ve
  sekstupol kaçıklığı. Geometrik faz (x × y kapalı yörünge çarpımı) yok.
- Dolumlar arası değişim (kayma) yok; simetri tam varsayılıyor. Tablo II'deki kayma kalemleri gerekçesiz.
- Spin izleme yok; sonuçlar birinci mertebe formülden.

## Bizim çalışmamızla ilişkisi (YORUM)

1. Bizim modelde de saptırıcı hatası yokken (σ_d = 0) polariteye bağlı kuadrupol merkezi kayması iz
   bırakmıyor (0.26 μm'de taban 0.03) → onların "B_x söner" sonucuyla tutarlı.
2. Bizim kalan terim saptırıcı rastgele hatalarıyla (σ_d) ÇARPIM: O ∝ Δ·σ_d. Kuadrupol içindeki B_x,
   polariteye bağlı 2B_x/g merkez kaymasına birebir eşdeğer → 1 nT ↔ 9.5 nm ↔ σ_d = 1e-5'te çift başına
   ~2 hedef, YANLI (HİPOTEZ: doğrudan test gerekli). Bu terim Lee ve diğ.'nin kapsamı dışında.
3. Tablo II'deki "subdominant" kayma kalemlerini bizim çalışma nicelendiriyor: HV kayması (ortak ε_c),
   zemin hareketi (Δq), flip mismatch (η). η: σ_d = 1e-5'te η = 1e-4 → 0.07, yani Δk ≲ 1e-5 → ~0.007:
   destekliyor. Kayma kalemleri ancak rastgele/sıraya bağlıysa ve +−−+ sırasıyla "subdominant"; "her
   dolumda çevirme" (+−+−) koşu sırasına bağlı kaymayı polariteye bağlı yapar.
4. Model doğrulaması için: onların Tablo III kapalı yörünge değerleri (1 nT, N = 0 ve 2) bizim
   izleyicideki halka boyu B_r seçeneğiyle (A_r cos Nθ) karşılaştırılabilir.
