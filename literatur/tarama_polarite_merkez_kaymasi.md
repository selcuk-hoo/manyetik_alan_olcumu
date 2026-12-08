# Literatür taraması: kuadrupol merkezinin polarite çevrilince kayması

Tarih: 2026-12-08. Hazırlayan: Claude (Anthropic yapay zekâ asistanı).
Etiketler: **BELGELENMİŞ** (kaynakta yazıyor), **YORUM** (kaynaktan ve bizim sonuçlarımızdan çıkarım),
**HİPOTEZ** (sınanmadı).

## Soru

Antitetik test ve kayma taraması (HIKAYE §6 madde 9) şunu gösterdi: polarite çevirme, yalnız bir polarite
koşusunda bulunan değişimi söndüremez. Bu değişim her çiftte aynı ve polariteye bağlıysa yanlılık bırakır.
Kuadrupol için sınır σ_d = 1e-5'te Δ ≈ 3–6 nm rms (12 desende 75 / 0.26 μm; 6 desende 43 / 0.26 μm) ve
σ_d ile ters orantılı. σ_d = 0'da çapraz terim kaybolur (taban 0.03), sınır yalnız karesel kısımdan gelir:
~1.5 μm. İki demet izleyici (mekanik kayma, rijit BPM) bu sınırı ~190 kat genişletir.
Soru: gerçek bir halkada kuadrupolün etkin merkezi polariteyle ne kadar kayar?

## Kendi belgelerimiz

- **BELGELENMİŞ** (Omarov PRD 105, 032001, Ek C): "Quadrupoles being maximally current dominated makes it
  possible to phase shift the lattice beta functions by reversing direction of the currents in all the magnetic
  quadrupoles." Polarite çevirmenin kusursuzluğu, kuadrupol alanının akımla orantılı olmasına dayandırılıyor.
  Demir histerezisi, kalıcı alan, dış alan ya da çevirmeler arası kararlılık için bir sayı verilmiyor
  (pdftotext ile tam metin tarandı: "polarit", "hysteres", "reproduc", "magnetic cent", "switch").
- Aynı makalede (Tablo, hibrit halka satırı): "Need to demonstrate strict stability of E-field direction with
  magnetic field flips." — yani çevirmeler arası kararlılık açık bir gereksinim olarak anılıyor, nicel değil.
- `notlar/PROJE_ANALIZI_VE_ONERILER.md` ve `makale_orbit_bastirma_en_v2.tex` (satır 427): manyetik merkez = mekanik
  merkez + B_dipol-hata / g. Polarite bağlamında kullanılmamış.

## Dış literatür

1. **BELGELENMİŞ** — pEDM durum raporu (arXiv:2504.12797, 2025): hava çekirdekli (air-core) kuadrupoller;
   hedef yerel dipol alan hatası < 10 μT ≈ 10 μm mekanik tolerans; düzeltme "independently driven coils" ile
   elektriksel. Prototip ~40 cm, açıklık 18 cm. (Kaynak: arama özeti; tam metin okunamadı, aşağıya bkz.)
2. **BELGELENMİŞ** — Snowmass / Fermilab raporu (arXiv:2205.00830, FERMILAB-PUB-22-611): polarite çevirmede
   kuadrupol akımı "within 0.1% of ideal current setting per flip" (η ≤ 1e-3). Başıboş alan hedefi
   "< 0.1 mG" (= 10 nT), fluxgate + trim bobinleri (Morse, FNAL 2021 sunumu). "local spin effects are kept
   below 1 nT B-field equivalent". (Arama özetleri.)
3. **BELGELENMİŞ** — CPEDM fizibilite raporu (CERN Yellow Report, arXiv:1912.07881): baskın sistematik radyal
   başıboş alan; zamanla değişen artık alan etkisini söndürmek için "alternating quadrupole polarities"
   öneriliyor; hibrit tasarım artık alan gereksinimini "by orders of magnitude" gevşetiyor. (Özetlerden bir
   kaynak "< 100 pT" diyor; doğrulanamadı.)
4. **BELGELENMİŞ** — Lee, Haciomeroglu, Huang, Meot, Morse, Omarov, Semertzidis, PRAB (2026),
   doi:10.1103/q8j2-k277: simetrik-hibrit halkada başıboş radyal manyetik alanın elektrik kuadrupol ve
   sekstupol alanlarıyla etkileşimi; demet ters çevirme ve kuadrupol polarite çevirmenin bu etkileri hedefin
   altına indirdiği. (Yalnız özet; tam metin okunamadı.)
5. **BELGELENMİŞ** — Demirli/kalıcı mıknatıslı kuadrupollerde merkezin uyarma akımıyla kayması (polarite değil,
   güç değişimi): ILC süperiletken prototip ±5 μm (5–100 A), ILC şartı ±5 μm / %20 güç değişimi
   (SLAC-PUB-13815); NLC ayarlanabilir kalıcı mıknatıs <1 μm / %20 şartı, ilk prototiplerde 5–10 μm,
   düzeltmeyle ~0.25 μm rms (SLAC-PUB-11721, SLAC-PUB-8859); FNAL değişken kuadrupollerde ~15 μm
   (Conf-01-269-E); QUAPEVA ±10 μm (arXiv:1712.03857). Ölçüm çözünürlüğü: döner bobinle bağıl merkez
   değişimi < 0.02 μm (IEEE, "Rotating coil apparatus with sub-micrometer magnetic center measurement
   stability"). Histerezis: ölçümlerde akım hep aşağıdan yaklaşılarak ya da ön çevrimle kontrol ediliyor.
   Kalıcı alan uyarma geçmişine bağlı (FNAL TM-340).
6. **Doğrudan eşleşme bulunamadı:** bir kuadrupolün manyetik merkezinin akım yönü ters çevrilince ne kadar
   kaydığını ölçen bir çalışma bulamadım (hızlandırıcı kuadrupolü için). Soğuk atom tuzaklarında polarite
   çevirme diferansiyel ölçüm olarak kullanılıyor (arXiv:2511.08797), ilgisiz bağlam.

## Yorum: hangi mekanizma polariteye bağlı kayma üretir?

- **YORUM — demir histerezisi pEDM için büyük ölçüde konu dışı.** Hava çekirdekli kuadrupolde alan akımla
  tam orantılı: B(−I) = −B(+I), merkez kaymaz. Akım kaynaklı mekanik etkiler (bobinlere Lorentz kuvveti ∝ I²,
  ısınma ∝ I²) iki polaritede aynıdır → polariteye bağlı değil, söner.
- **YORUM — asıl aday: akımla birlikte DÖNMEYEN her alan.** Kuadrupolün içinde akımdan bağımsız bir B_s
  alanı varsa toplam alan +g(x − q) + B_s ve −g(x − q) + B_s; etkin merkez q − B_s/g ve q + B_s/g.
  Yani **B_s, polariteye bağlı 2B_s/g'lik bir merkez kayması ile kuadrupol içinde birebir eşdeğer.**
  Kaynaklar: (a) kalkanın bıraktığı artık/başıboş alan; (b) **pEDM'in dipol hatası düzeltme bobinleri** —
  mekanik ofsetin dipol hatası (g·ofset) polariteyle döner, düzeltme akımı da birebir dönmelidir; dönmeyen ya
  da kusurlu dönen kısım B_s olarak kalır; (c) komşu elemanların (saptırıcı değil, manyetik) kaçak alanı.
- **YORUM — sayılar (bizim modelimiz g = 0.21 T/m, 48 kuadrupol, kuadrupol başına bağımsız rastgele B_s):**
  1 nT ↔ 2B_s/g ≈ 9.5 nm. Polariteye bağlı sınır σ_d = 1e-5'te 3–6 nm → **B_s ≲ 0.4–0.6 nT rms**;
  σ_d ile ters orantılı: σ_d = 1e-4'te ~50 pT; σ_d → 0'da çapraz terim kalkar, sınır ~70 nT (karesel kısım).
  Karşılaştırma: literatürdeki kalkan hedefleri 1–10 nT. **σ_d ≳ 1e-5 ise bu hedefler polariteye bağlı
  kanal için yetmeyebilir.** pEDM'in 10 μT dipol hatası için: düzeltme bobininin polariteyle dönüşü
  ~0.5 nT / 10 μT ≈ 5×10⁻⁵ bağıl doğrulukla eşleşmeli (σ_d = 1e-5, tahmin).
- **YORUM — izleyici:** bu kayma mekanik değil; BPM'ler oynamaz. Yörünge yine değişir (R·Δq_etkin), bu yüzden
  izleyici polariteler arası sistematik yörünge farkını çok sayıda dolumun ortalamasıyla **tespit**
  edebilir. Ama düzeltme için fitin modeli ρ = 0 olmalı (Δr = R·Δq, I terimi yok) ve simetrik desenler
  yörüngeye neredeyse görünmez (projenin baştaki no-go'su). Bizim 190 katlık kazancımız bu durum için
  geçerli değil.

## Hipotezler (sınanmadı)

- **HİPOTEZ 1:** Başıboş alanın polarite çevirmede bıraktığı kalan sahte EDM ≈ (polariteye bağlı merkez
  kaymasının çapraz terimi) = 43–75 × (2B_s/g / 0.26 μm) × (σ_d/1e-5). Kuadrupol içindeki kısım için eşdeğerlik
  birebir (alan ifadesi aynı); kuadrupol dışındaki (saptırıcı, boşluk) başıboş alan bu hesaba girmiyor.
  Doğrudan test: + koşusunda merkez q − B_s/g, − koşusunda q + B_s/g (mevcut altyapıyla birkaç koşu).
- **HİPOTEZ 2:** Düzgün (bütün kuadrupollerde aynı) B_s'de etki çok daha küçük olabilir: kapalı yörünge yeni
  merkezlere kendiliğinden kayar (hibrit halkanın radyal alan öz-telafisiyle aynı fikir). Sınadığımız desenler
  kuadrupolden kuadrupole bağımsızdı.
- **HİPOTEZ 3:** Lee ve diğ. (PRAB 2026) başıboş radyal alanı elektrik kuadrupol/sekstupol alanlarıyla
  inceliyor; saptırıcı alan ve roll hatalarıyla (ε, φ) çapraz terimi kapsayıp kapsamadığı tam metinden
  kontrol edilmeli. Kapsamıyorsa bu, makalemize özgün ve somut bir katkı olur; kapsıyorsa sonuçları
  karşılaştırılmalı.

## Taramanın sınırları

- Bu oturumda arxiv.org ve osti.gov tam metinlerine erişim izin denetiminden geçmedi; yukarıdaki dış kaynak
  bilgileri arama motoru özetlerinden. Sayılar (10 μT, 0.1%, 0.1 mG, 1 nT) tam metinden doğrulanmalı.
- Taranmayanlar: INSPIRE-HEP, Crossref/OpenAlex sistematik sorgusu, IPAC/IMMW (manyetik ölçüm atölyesi)
  arşivlerinin tam metni. IMMW özellikle "polarite ters çevirmede manyetik eksen" ölçümü için en olası yer.
- Elle aranabilecek ifadeler: "magnetic axis" "current reversal" quadrupole; "polarity reversal" "magnetic
  center" IMMW; "bipolar quadrupole" "magnetic centre" hysteresis; "air-core quadrupole" EDM "polarity";
  "residual field" "polarity switching" EDM ring; Lee Haciomeroglu Meot "stray radial" PRAB 2026.

## Kaynaklar

- Omarov ve diğ., PRD 105, 032001 (2022) — repoda PDF.
- pEDM durum raporu: https://arxiv.org/abs/2504.12797
- Snowmass raporu: https://arxiv.org/abs/2205.00830 ; FNAL sunumu:
  https://indico.fnal.gov/event/48469/contributions/214616/attachments/143475/181505/Storage_Ring_EDM_Experiment_May_2021.pdf
- CPEDM: https://arxiv.org/abs/1912.07881 ; https://cds.cern.ch/record/2654645
- Lee ve diğ., PRAB (2026): https://journals.aps.org/prab/abstract/10.1103/q8j2-k277
- Hibrit halka: https://arxiv.org/abs/1806.09319
- SLAC-PUB-13815: https://www.slac.stanford.edu/pubs/slacpubs/13750/slac-pub-13815.pdf
- SLAC-PUB-11721: https://slac.stanford.edu/pubs/slacpubs/11500/slac-pub-11721.pdf
- SLAC-PUB-8859: https://www.osti.gov/servlets/purl/798862/
- FNAL Conf-01-269-E: https://lss.fnal.gov/archive/2002/conf/Conf-01-269-E.pdf
- QUAPEVA: https://arxiv.org/pdf/1712.03857
- Döner bobin: https://www.researchgate.net/publication/224635675
- FNAL TM-340: https://lss.fnal.gov/archive/test-tm/0000/fermilab-tm-0340.pdf
