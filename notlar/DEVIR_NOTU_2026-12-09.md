# Devir notu — 9 Aralık 2026

Hazırlayan: Claude (Anthropic yapay zekâ asistanı). Çalışma dalı: `claude/brave-allen-92wn61`.

> **Güncel durum için önce `notlar/DEVIR_NOTU_2026-12-10.md`** (dal değişti; C testi 12 desen ve birleşik senaryo bitti; HIKAYE §1–2 yeniden yazıldı; Mac v5 koşuyor).
Bu not, revizyon çalışmasını yeni bir oturumda kaldığı yerden sürdürmek için yazıldı. Bağımsız okunabilir.

---

## 0. Yeni oturumda ilk 15 dakika

1. Bu notu baştan sona oku.
2. Sonra sırayla:
   - `makale_v3_tr.pdf`: güncel Türkçe taslak, 12 sayfa.
   - `HIKAYE_VE_NOTASYON.md` §3 (notasyon) ve §6 madde 8–10 (sonuçlar).
     **§1–2 eski kurguda kaldı (bkz. §3 aşağıda).**
   - `cevap_mektubu_v2.tex`: gerçek hakem metinleri `\referee{...}` bloklarında (Hakem A ve B).
     `review-1.md` bir iç değerlendirmedir, gerçek hakem değil.
   - `CLAUDE.md` tuzak 10–11.
3. **C testinin durumuna bak** (§5.1). 72 satırda biter:
   ```bash
   cd revizyon
   wc -l sonuclar/teshis_sim_antisim_spin.jsonl
   ps aux | grep teshis_sim_antisim | grep -v grep
   python3 tests/teshis_sim_antisim_spin.py ozet
   ```
   Koşmuyorsa ve 72'den azsa aynı komutla yeniden başlat. Kaldığı yerden devam eder:
   ```bash
   nohup python3 tests/teshis_sim_antisim_spin.py -w 4 > /tmp/simanti.log 2>&1 &
   ```
   Konteyner yeniden başlayınca arka plan işler ölür.

---

## 1. Proje ve revizyon bağlamı

- **Makale:** arXiv:2608.04647 (v1, kaynak `makale_orbit_bastirma_en.tex`). PRAB'a gönderildi, majör revizyon istendi.
- **Hakem soruları** (`cevap_mektubu_v2.tex`):
  - **A1.** Saptırıcı alan ve roll hataları (bağıl 1e-4, 0.1 mrad → tek saptırıcıdan ~400 μm yörünge). Rolleri ne?
  - **A2.** Kuadrupol kayması konuma bağlı (göreli hata ∝ √uzaklık, ATL tipi). Spin, yörünge gibi uzun dalgaları bastırır mı?
  - **A3.** Elektrostatik ve manyetik düzelticilerin farkı açıkça yazılmalı.
  - **A4.** Makale çok uzun.
  - **B1.** Örgü şekli ve optik grafiği yok.
  - **B2.** Simetrik/antisimetrik tanımları çok geç geliyor; indeksler tanımsız.
  - **B3.** "Düşük SVD modları simetrik" iddiasının açıklaması ve kanıtı yok.
  - **B4.** Yöntem tek paragrafta anlatılmış; açık algoritma ve başarım değerlendirmesi gerekli.
- **Makale dosyaları:**
  - `makale_orbit_bastirma_en_v2.tex` (Kasım): İngilizce v2, ESKİ ÇERÇEVE. "Polarite çevirmeden" ve
    "bireysel saptırıcı trimi" iddiaları artık geçersiz.
  - `makale_orbit_bastirma_tr_v2_uzun.tex`: eski Türkçe uzun sürüm.
  - **`makale_v3_tr.tex/.pdf`: YENİ, yön simetrisi kurgusu, 12 sayfa.**
  - `cevap_mektubu_v2.tex`: eski çerçevede; yeniden yazılmalı.

---

## 2. Kullanıcıyla çalışma kuralları (kalıcı)

**Dil ve notasyon**
- Türkçe, kısa ve sade yaz. Sıkıştırılmış jargon kullanma, **terim uydurma**.
  Kullanıcı "1 hedef" kısaltmasına sert itiraz etti.
- HIKAYE §3 notasyonunu kullan:
  - f: bir demetin düşey spin dönme hızı, nrad/s; 1 nrad/s ≙ 1e-29 e·cm.
  - D± = ½(f_CW − f_CCW): tek polaritede EDM kanalı. S± = ½(f_CW + f_CCW): ortak kanal.
  - D̄ = ½(D₊ + D₋): iki polarite birleşince kalan sahte EDM.
  - "D̄ = 1 nrad/s" yaz; "1 hedef" ya da "hedef birimi" deme.

**Dürüstlük**
- Tahminleri "(tahmin)" diye işaretle.
- Negatif sonuçları açıkça yaz.
- Desen (seed) sayısını ve parametreleri ver.

**Odak (çok önemli)**
- Yan test açma. Her test önerisinde hangi hakem sorusuna ya da makalenin hangi cümlesine hizmet ettiğini yaz;
  bağ yoksa önerme.
- Kullanıcının sözleri: "maksadımız bütün problemleri çözmek değil, faydalı bir yöntem tanıtmak";
  "sürekli oradan oraya sürüklenmek istemiyorum".

**Stratejik kaygı**
- v1'in özü (simetrik bileşene doğal körlük) korunmalı.
- "Bu başka makale olmuş" izlenimi verilmemeli.
- Test edilmemiş geniş iddialardan kaçınılmalı; bunlar kırılganlığın kaynağıydı.

**Kod ve koşular**
- "Mevcut kodu bozma; yeni dosyalarda ya da ayrı dalda çalış."
- Mac artık kullanılmıyor ("Hepsini sen yap"). Koşular bu konteynerde, 4 çekirdekte.
- Bir spin görevi bir çekirdekte ~9 dk sürer; 4 işçiyle saatte ~27 görev.

**Belgeler**
- Yazar satırına kullanıcıyı koyma; "Hazırlayan: Claude (Anthropic yapay zekâ asistanı)".
- Grafikler PDF+PNG.
- Belgeler LaTeX → PDF, XeLaTeX + polyglossia.

**Git**
- Dal `claude/brave-allen-92wn61`. Her şeyi commit+push et. Stop hook izlenmeyen ya da değişmiş dosyaları
  commit ettiriyor.
- Commit mesajı şu iki satırla biter:
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01488dWZ6gxcVxPNfscxk9Zj
  ```
- CLAUDE.md "main'e push" diyor, ama bu oturumun talimatı yalnız bu dal. main'e yalnız açık izinle push et.
- Tag push 403 veriyor.

**Gizlilik**
- Kullanıcının e-postası ve kişisel bilgisi hiçbir dış servise gönderilmez.

---

## 3. KURGU KARARI (9 Aralık 2026) — en önemli bölüm

**Nasıl karar verildi.** Kullanıcı önce, polarite çevirmenin zorunlu olduğuna çok hızlı karar verildiğini
söyledi ve "yan yol" aradı. Bulunan dört yan yol v1'i korumuyordu:
- saptırıcı hatasının metrolojiyle ölçülmesi;
- saptırıcıya BBA benzeri modülasyon;
- optiği değiştirmek;
- polarite yerine |g|'yi değiştirmek.

Bunun üzerine "yön simetrisi" kurgusunda anlaşıldı. Kullanıcı bu kurguyla makalenin yazılmasını istedi ve
`makale_v3_tr.tex` buna göre yazıldı.

**Tez.** Demet yönü ters çevrilince manyetik kuvvetler işaret değiştirir, elektrik kuvvetler değiştirmez:
CW(+g) ≡ CCW(−g). Kapalı yörüngenin neyi görüp neyi göremediğini bu tek ilke belirler.
- Kuadrupol kaçıklığı ikiye ayrılır:
  - **Antisimetrik:** yönle işaret değiştirir, yörüngede güçlüdür.
  - **Simetrik:** yaklaşık işaret değiştirmez, yörüngede 4–7 kat zayıftır; oran tan(μ/4).
- Simetrik tarafta başka hatalar da saklanır:
  - BPM ofsetleri → başlangıç BBA'sı gerekir.
  - Saptırıcı hataları → polarite çevirme gerekir (σ_d ≲ 5e-7 değilse).
- Görülebilen kısım iki demet izleyiciyle BBA'lar arasında izlenip düzeltilir.

**v1'den geri çekilenler ve düzeltilenler**
- "~100 kat bastırma" → 4–7 kat. Düzgün-odaklama yaklaşımı √β farkını kaçırıyordu.
- "Toplam simetriği taşır, fark kördür" → yalnız her demetin okuması kendi √β'sına bölünürse doğru.
  Ham toplam iki parçayı eşit görür.
- "Polarite çevirme gerekmez, süre yarıya iner" → yalnız saptırıcı statik hataları σ_d ≲ 5e-7 ise.
- v2'nin "bireysel saptırıcı trimi" iddiası BPM'lerin laboratuvara sabit olduğu (ρ=0) varsayımıyla elde
  edilmişti. Kuadrupole sabit BPM'lerle (ρ=1) geçersiz.

**Bekleyen iş.** `HIKAYE_VE_NOTASYON.md` §1–2 HENÜZ GÜNCELLENMEDİ. Hâlâ "Omarov şeması merkezde, izleyici
çevirmenin koşulu" diyor. Bağlayıcı belge taslağın gerisinde kaldı; ilk işlerden biri (§5.2).

**Kullanıcının itirazları**
- v1'in asıl merkezi izleme monitörü değil, simetrik bileşene doğal körlüktü; "izlemeyi zorla birinci yapmaya
  çalışıyoruz".
- Kurgu bu yüzden simetrik/antisimetrik ayrımını merkeze koyuyor; izleyici ikincil çıktı olarak kalıyor.

---

## 4. Bu oturumda yapılanlar ve sonuçlar

### 4.1 Literatür
- Lee ve diğ., PRAB 29, 094701 (2026), başıboş radyal manyetik alan. Repoda `Lee_PRAB_29_094701.pdf`,
  özeti `literatur/ref_lee_prab2026.md`.
- Polarite çevrilince kuadrupol merkezinin kayması taraması: `literatur/tarama_polarite_merkez_kaymasi.md`.
  Bu kaymayı doğrudan ölçen bir hızlandırıcı çalışması bulunamadı.

### 4.2 Motor düzeltmesi
- `revizyon/integrator_rev.cpp` (af3d073): N ≠ 0 harmonik radyal alan yaylarda halka azimutunu (θ_e+φ)
  kullanıyor. N = 0 yolu değişmedi.

### 4.3 Başıboş alan (HIKAYE §6.10)
Mac'te koşuldu, sonra burada sürdürüldü. Notasyon: O = alanla doğrusal kısım, nrad/s cinsinden.

**Yörünge doğrulaması (Lee ile):**

| Harmonik | Bizim | Lee |
|---|---|---|
| N = 0 | 1.55 μm | 1.45 μm |
| N = 2 | 6.07 μm | 6.84 μm |

**Testler:**
- **A, kuadrupol içi alan.** 1 nT rms alan, 9.5 nm'lik polariteye bağlı merkez kaymasına eşdeğer.
  O = 2.06 (σ_d = 1e-5). D̄ = 1 için ≈ 0.5 nT rms.
- **C, düzelticilerin polariteyle eksik dönmesi.** κ = 1e-4 → O = 0.054, ihmal edilebilir.
- **B, halka boyu B_r cos Nθ, yörünge düzeltilmeden.**
  - N = 2 → O rms 90 / nT. D̄ = 1 için ~10 pT gerekir.
  - N = 0 → 0.23.
  - Mekanizma: saptırıcı ε'unun yatay yörüngesi × alanın düşey yörüngesi (yalnız ε: 1.00×; yalnız φ: ~0).
- **Düzeltmeli testler.** Alanın düşey yörüngesi her polaritede düzeltildi (6 desen):

  | Düzeltme | O rms |
  |---|---|
  | D1: tek ayar, + polaritede bulunur | 0.93 |
  | D1b: saptırıcı radyal-B düzeltici, tek ayar | 0.32 |
  | D2: saptırıcı radyal-B, polarite başına ayar | 0.23 |
  | D3: kuadrupol içi düzeltici | 0.16 |
  | D4: ε yatay trimle silinir | 0.10 |

  Sonuç: D̄ = 1 için ~3–6 nT yeterli.
- **Model artefaktı.** Varsayılan motor `DEFL_BR`'yi sabit global X yönünde uyguluyordu. Bu, yay boyunca
  ~%6.5 boyuna sızıntı ve yapay O ≈ 19 demekti.
  - Çözüm: `-DDUZELTICI_RADYAL` ile derlenen `lib_integrator_rev_radyal.so`, `INTEGRATOR_REV_LIB` ortam
    değişkeniyle seçilir.
  - Varsayılan derleme bit-bit aynı kaldı. CLAUDE.md tuzak 11.
- **Betikler:** `tests/teshis_basibos_alan.py`, `teshis_basibos_dogrulama.py`, `teshis_basibos_duzeltme.py`
  (D1/D1b/D2 satırları ARTEFAKT), `teshis_basibos_cerceve.py` (radyal motor; geçerli D1/D1b/D2).

### 4.4 Repo temizliği (16834d8)
- Notlar `notlar/` klasörüne taşındı; liste ve geri getirme yolu `notlar/temizlik_2026-12.md`.
- **Grup 4 (eski araştırma hatları) için kullanıcı kararı bekliyor:** sil / `arsiv/` klasörüne taşı / kalsın.

### 4.5 Manyetik merkez kayması (HIKAYE §6.9)
Betik `tests/teshis_manyetik_merkez.py`. Kurulum: σ_d = 1e-5, 6 desen; − ölçümünde manyetik merkez 0.28 μm rms
kaymış, kuadrupol ve BPM yerinde. D̄ rms:

| Durum | D̄ rms |
|---|---|
| İzleyici yok | 43 |
| İzleyici, mekanik sanan modelle (ρ = 1) | 3.9 |
| Doğru model (ρ = 0), tek çift | 1.1 |
| Doğru model, çok çiftin ortalaması | 0.18 |
| Karşılaştırma: mekanik kayma, iki demet | 0.36 |

Sınır izleyicisiz 6 nm'den ~1.5 μm'ye çıkıyor; bu ~150 nT kuadrupol içi alana karşılık gelir (tahmin).

### 4.6 A testi: yön paritesi
Betik `tests/teshis_yon_paritesi.py`, saniyeler sürer, yalnız tepki matrisleri; çıktı `sonuclar/teshis_yon_paritesi.json`.
- **Korelasyon:** kuadrupol R'nin CW–CCW korelasyonu −0.91; saptırıcı D'ninki +0.95.
- **Tek demette** simetrik kazanç antisimetriğin 0.239'u (x) ve 0.206'sı (y).
  - Ham toplamda antisim/sim oranı 0.99, yani ayrışma yok.
  - √β normalize edilince toplamda antisim/sim 0.18 (x) ve 0.14 (y); farkta sim/antisim de aynı.
  - En iyi normalizasyon taranınca r = 1.36 ve 0.74 bulundu; bu tam √(β_F/β_D).
  - Normalize simetrik kazanç 0.152 ve 0.151; analitik (√β_F−√β_D)/(√β_F+√β_D) = 0.154 ve 0.147.
- **Saptırıcı kör yönleri (ρ = 1, iki demet, [kuadrupol | saptırıcı]):**
  - 96 yönden 47'si kör (göreli tekil değer < 1e-3).
  - Gizleyen kuadrupol deseni %99.4 (x) ve %99.7 (y) simetrik.
  - Ters demetteki u, düzeltmesiz yörüngenin %18 (x) ve %8'i (y).
  - ρ = 0'da kör yön 3–5; koşul sayısı 5.6e3 ve 7.9e3.
- **ρ = 1, yalnız kuadrupol:** tek demetin en kör 3 yönü %99.5–100 simetrik (demet bu desenleri izliyor).
  Ters demet bunları 10–30 kat daha iyi görüyor.

### 4.7 C testi: simetrik bileşen spinde güçlü mü? (BİTTİ — EVET, EDM kanalında)
Bkz. §5.1 ve HIKAYE §6 madde 11. Taslak §3.3 ("Sonuç 2"), özet, Tablo 2 ve sonuç buna göre güncellendi.

### 4.8 Türkçe v3 taslağı
`makale_v3_tr.tex/.pdf`, 12 sayfa.
- **Bölümler:**
  1. Giriş
  2. Halka ve yöntem
  3. Yön simetrisi: ilke; Sonuç 1–4; düzelticiler; iki taraf tablosu
  4. İki demetle izleme: algoritma; polarite çevirmeli şemada rolü; tek polarite ve BPM montajı; uzun dalga; başıboş alan
  5. Bir haftalık işletme
  6. Gereksinimler ve sonuç
- **Ekler:**
  - A: donmuş spin enerjisi.
  - B: tan(μ/4) ve normalize toplam/fark türetmesi.
  - C: hakem sorusu → bölüm eşlemesi.
  - E: kaynaklar ve reprodüksiyon.
- **İki kırmızı "Bekliyor" kutusu:** §3.3 (C testi) ve §5 (polarite çevirmeli birleşik senaryo).
- Bazı sayılar v2'den (Kasım) alındı ve bu taslak için yeniden koşulmadı. Ek E'de işaretli:
  spin kanalları (ss/sa/as/aa, tek demet f), BPM montajı tablosu, bir haftalık senaryo, saptırıcı birinci
  mertebe, düzeltici türü.

---

## 5. Açık işler (öncelik sırasıyla)

### 5.1 C testi — 4 desenle bitti; 12 desene genişletme MAC'TE (revizyon/mac_v4.sh; kullanıcı onayı, 2026-12-09)
- Yerel koşu durduruldu (72/216 satır, hepsi 4 desenin; yeni desenlerden satır yok). Mac sonuçları push edince
  `git pull` ile gelir; sonra aşağıdaki "Bitince" adımları.
- Genişletme: `SEEDS = range(12)`, toplam 216 görev (72'si bitti; 144 yeni, ~5.5 saat, tahmin). Öncelik sırası
  ss, aa, r1_tam, r2_tam, r1_ss, r1_aa, sa, as, tam. Durum: `wc -l sonuclar/teshis_sim_antisim_spin.jsonl` (216'da biter);
  durmuşsa `nohup python3 tests/teshis_sim_antisim_spin.py -w 4 > /tmp/simanti.log 2>&1 &` (kaldığı yerden).
  Bitince: `ozet` (dengesizlik + desenler üzerinden bootstrap aralığı + r1/r2 medyan/maks/hedef-üstü sayısı) →
  makale_v3_tr.tex §3.3 Tablo 3 ve metindeki sayılar, özet, sonuç; HIKAYE §6 madde 11 — hepsi 4 desenden 12'ye güncellenecek.
- 4 desenle sonuç (aşağıda) zaten işlendi:
`revizyon/tests/teshis_sim_antisim_spin.py`; σ_d = 0, polarite +, 10 μm rms, desen 0–3, EDM kanalı D.
- Ham desen parçaları (D rms): tam 140, ss 11.5, sa 75, as 94, aa 28; bilineerlik tam (≤ 0.024).
- aa EDM kanalında söner (f_CW ≈ f_CCW → ortak kanal); simetrik içeren parçalar yörünge çarpımı başına 7–18 kat
  ağır; D(ss)/D(aa) = 0.42 vs yörünge 0.06 → dengesizlik 6.9.
- Düzeltme (ρ = 0, 1 μm gürültü): tek demet D 9.3 (artığın simetrik parçası 8.0, antisimetrik 0.28); iki demet 0.08.
- **v1'in merkez iddiası EDM kanalında doğrulandı.** İşlendi: HIKAYE §6 madde 11; makale_v3_tr.tex §3.3, özet,
  Tablo 2 (iki taraf), §4.3, sonuç, Ek E.
- **Kullanıcıya sorulacak:** bu artık makalenin ana bulgusu olduğundan (a) 6–12 desene çıkmak (hakem M5
  istatistik eleştirisi; ~2–4 saat), (b) gürültü taraması (14 nm–1 μm; tek demetin hangi gürültüde hedefi aştığı)
  yapılsın mı? Ayrıca HIKAYE madde 4 (ρ = 1, σ_d = 1e-5 kayma testi) ile çelişki yok: rejim farklı.

### 5.2 HIKAYE §1–2'yi yeni kurguya göre yeniden yaz
Bağlayıcı belge bu. Taslak şu an ondan ileride.

### 5.3 Birleşik senaryo — v2 betiği yazıldı, MAC'TE koşuyor (revizyon/mac_v4.sh)
Betik `revizyon/birlesik_senaryo_v2.py`; fizik `birlesik_senaryo.py` ile aynı, değişenler:
- Koşu sırası etkisi: spin üçlülerde (+, −, +) ölçülür; iki komşu çift birlikte, D̄_üçlü = ¼[D(+) + 2D(−) + D(+)]
  (+−−+ ile eşdeğer). Sıraya bağlı kısım ½[D̄(+,−) − D̄(−,+)] ayrıca raporlanır.
- Çıktı: üçlüden üçlüye rms (rastgele, deney sonunda ÷√4e4) ve desen başına gün ortalaması ± std. hata (yanlılık).
- Eşleştirme: izleyici gürültüsü ayrı üreteçten → aynı desende A/B/C aynı kusur dizisini görür.
- Gruplar: cekirdek (σ_d 1e-5; A, B, C; r_i 1e-8), stres (r_i 1e-7; A, C), sigma (σ_d 1e-6, 3e-5; A, C); 4'er desen;
  36 görev/yapılandırma; toplam 1296 görev (~18 sa, -w 8, tahmin).
- Komutlar: `python3 birlesik_senaryo_v2.py plan | edm -w 8 --grup cekirdek | ozet`.
- Sonuç gelince: makale §5 "Bekliyor" kutusu, HIKAYE §6'ya yeni madde.
- Varsayım notları: η her koşuda rastgele (sistematik η ayrı: HIKAYE §6 madde 9); BPM'ler kuadrupole bağlı (ρ = 1).

### 5.4 İngilizce v3 ve cevap mektubu
- `cevap_mektubu_v2.tex` eski çerçevede. Değişmesi gereken ifadeler: "removed in initial calibration",
  "individual deflector trims", "without polarity reversal".
- Hakem eşlemesi `makale_v3_tr` Ek C'de.

### 5.5 Diğer
- Başlık kararı (HIKAYE §7).
- Şekiller İngilizce etiketli (fig_v2_optics, fig_v2_modes, fig_orbit_cwccw). BPM montaj şekli E1–E4
  etiketli olduğu için taslakta tabloya çevrildi. Türkçe etiket istenirse yeniden üretilmeli.
- Repo temizliği grup 4 kararı.
- Başıboş alanın açıkları (N ≠ 2 harmonikleri, BPM gürültüsüyle düzeltme, σ_d bağımlılığı): YALNIZ hakem
  sorarsa. Kullanıcı yan test istemiyor.

---

## 6. Taslakta kullanılan başlıca sayılar ve kaynakları

| Büyüklük | Değer | Kaynak |
|---|---|---|
| Kuadrupol R / saptırıcı D, CW–CCW korelasyonu | −0.91 / +0.95 | teshis_yon_paritesi.py |
| Tek demet sim/antisim kazancı | 0.24 (x), 0.21 (y) | teshis_yon_paritesi.py |
| Harmoniğe göre oran | m ≤ 3'te 0.15–0.25; m = 12'de 1 | v2 Şekil 2 (fig_v2_modes) |
| √β-normalize ayrışma | %82–86 temiz; sim kazancı 0.15 | teshis_yon_paritesi.py |
| Tek demet kanalları (10 μm, 3 desen, f_CCW) | ss 4.8, sa 80, as 64, aa 381; toplam 463 | v2 |
| Referanssız 100 μm BPM ofseti | ~200× hedef | v2 |
| Tek saptırıcıdan yörünge | ε = 1e-4 → 418 μm; φ = 0.1 mrad → 525 μm | v2 |
| Saptırıcı kör yönleri, gizleyen desen | 47/96; %99.4–99.7 simetrik | teshis_yon_paritesi.py |
| \|D₊\| (çevirmesiz) vs σ_d = 0, 1e-6, 1e-5, 3e-5, 1e-4 | 0.02, 2.8, 446, 3.7e3, 4.1e4 | kusurlu_polarite.py --ozet |
| Kusursuz çevirme D̄ (σ_d = 1e-5, 12 desen) | 0.022 | kusurlu_polarite |
| Polariteye bağlı 0.3 μm kayma, D̄ medyan (yok / tek demet / iki demet) | 43.7 / 11.5 / 0.23 | kusurlu_polarite |
| Rastgele kayma (antitetik) | çift başına rms 75 → 4e4 çiftte 0.37; yanlılık ≤ 0.12 | HIKAYE §6 madde 8 |
| Polariteye bağlı kayma sınırı (izleyicisiz → iki demet) | 6 nm → ~1 μm (190×) | HIKAYE §6 madde 9 |
| η = 1e-4 / 1e-3 | D̄ 0.07 / 0.69 (4/12 hedef üstü) | kusurlu_polarite |
| Birikim 4.7 μm & η = 1e-4 | 0.33; BBA düzeyinde 0.07 | HIKAYE §6 madde 9 |
| Ortak saptırıcı kayması 1e-5 → fitle ortak trim | 13.4 → 0.036 | kusurlu_polarite |
| Bağımsız saptırıcı kayması 1e-7 | çift başına 4.5 → deney sonunda 0.02; polariteye bağlıysa ≲ 2e-8 | HIKAYE §6 madde 8–9 |
| BPM montaj tablosu (5 μm simetrik kayma, σ_d = 0) | ρ=0: 0.008/0.005; ρ=1: 3.5 / 0.006 / 0.19 / 0.003 | v2 Tablo |
| σ_δ toleransı | iki demet 1 μm'ye kadar tabanda; tek demet 1 μm'de 7/8 desende hedef üstü | v2 |
| ATL desenleri | simetrik varyansın %84'ü | v2 |
| Bir hafta (σ_d = 0, çevirmesiz) | iki demet 0.05–0.09 (en çok 0.18); tek demet ~1.2; yalnız BBA ~45 | v2 |
| Düzelticiler | kuadrupol içi ΔB ~1 μT; elektrostatik yan etki 1.3–7.6 | v2 |
| Fırlatma noktası testi | sabit momentum 1088 / 2729 / −456 / 95; donmuş spin 81.9–82.0 | v2 Ek A |

---

## 7. Tuzaklar ve dersler

- **`DEFL_BR`** (saptırıcı radyal-B düzeltici) varsayılan derlemede sabit global X yönünde uygulanır.
  Spin işinde yerel radyal derlemeyi kullan: `INTEGRATOR_REV_LIB=lib_integrator_rev_radyal.so`, HER import'tan
  önce ayarlanmalı. CLAUDE.md tuzak 11.
- **`dipole_tilt`** spin işinde kullanılmaz (tuzak 10).
- **BPM montajı (ρ) sonuçları kökten değiştirir.**
  - Saptırıcı sıfır uzayı yalnız ρ = 1'de var.
  - v2'nin trim sonuçları ρ = 0 içindi.
  - Manyetik merkez kaymasında izleyici modeli ρ = 0 olmalı.
- **Ham iki-demet toplamı** simetrik ile antisimetriği ayırmaz; √β normalizasyonu gerekir.
- **Tek demet f ile EDM kanalı D farklı davranır.** aa katkısı D'de söner; tek demet istatistiğini D'ye taşıma.
- **Polariteye bağlı ve rastgele kayma ayrımı** (antitetik test): rastgele kayma ortalamayla söner; yalnız
  polariteye bağlı kayma sistematik kalır.
- **İçe aktarma tuzakları.** `build_rtrue` import edilince cwd'yi değiştirir. Birçok `teshis_*.py` betiğinde
  main koruması yok, import edilince koşmaya başlar. İçlerine AST ile ya da okuyarak bak.
- **Konteyner yeniden başlarsa** arka plan işler ölür. Bütün koşu betikleri jsonl anahtarına göre kaldığı
  yerden devam eder; aynı komutla yeniden başlat.
- **Derleme.** İngilizce `makale_*_en_v2.tex` (revtex4-2) bu ortamda derlenmez. Türkçe XeLaTeX derlenir.
  `xelatex makale_v3_tr.tex`, iki kez.
- **Motor değişikliği.** `integrator_rev.cpp` değişirse:
  ```bash
  g++ -O3 -shared -fPIC -std=c++17 integrator_rev.cpp -o lib_integrator_rev.so
  ```
  Radyal sürüm için aynı komuta `-DDUZELTICI_RADYAL` ekle ve çıktıyı `lib_integrator_rev_radyal.so` yap.

---

## 8. Bu oturumda eklenen ya da değişen dosyalar

- **Kök:**
  - `makale_v3_tr.tex/.pdf` (yeni taslak).
  - `HIKAYE_VE_NOTASYON.md` (§6.9 manyetik merkez maddesi, §6.10 başıboş alan).
  - `CLAUDE.md` (tuzak 11; dizin haritası temizlikte yenilendi).
- **`revizyon/`:**
  - `integrator_rev.cpp`: `DUZELTICI_RADYAL` seçeneği; yay harmonik alan düzeltmesi.
  - `integrator_rev.py`: `INTEGRATOR_REV_LIB` ortam değişkeni.
  - `lib_integrator_rev_radyal.so`.
  - `mac_v3.sh`: artık gerekmiyor.
- **`revizyon/tests/`:** `teshis_basibos_alan.py`, `teshis_basibos_dogrulama.py`, `teshis_basibos_duzeltme.py`,
  `teshis_basibos_cerceve.py`, `teshis_manyetik_merkez.py`, `teshis_yon_paritesi.py`,
  `teshis_sim_antisim_spin.py`.
- **`revizyon/sonuclar/`:** bunların jsonl ve json çıktıları; `MAC_OZET_v3.md`; `basibos_durumlar.json`;
  `basibos_duzeltme*.json`.
- **`literatur/`:** `ref_lee_prab2026.md`, `tarama_polarite_merkez_kaymasi.md`.
- **`notlar/`:** `temizlik_2026-12.md`, bu not.

---

## 9. Sık kullanılan komutlar (`revizyon/` içinden)

```bash
python3 tests/teshis_yon_paritesi.py                    # yön paritesi + sim/antisim oranları (saniyeler)
python3 tests/teshis_sim_antisim_spin.py ozet           # C testi özeti
python3 tests/teshis_manyetik_merkez.py ozet            # manyetik merkez
python3 tests/teshis_basibos_cerceve.py ozet            # başıboş alan, radyal düzeltici (D1/D1b/D2)
python3 tests/teshis_basibos_duzeltme.py ozet           # başıboş alan, D3/D4 ve yörünge tanısı
python3 kusurlu_polarite.py --ozet                      # σ_d taraması, polarite kusurları, izleyici
cd .. && xelatex makale_v3_tr.tex && xelatex makale_v3_tr.tex   # taslağı derle
```
