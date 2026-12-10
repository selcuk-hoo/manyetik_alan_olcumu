# Revizyon v3 — hikâye ve notasyon (bağlayıcı)

Bu dosya, makalenin (İngilizce) ve Türkçe uzun sürümün yeniden yazımında **tek kaynak**tır. Metin buna göre
kurulur; buradan sapan her şey ya burada güncellenir ya da metinden çıkar. Tarih: 2026-12-07; §1–2 yön simetrisi
kurgusuna göre 2026-12-10'da yeniden yazıldı.

## 1. Ana fikir (yeniden yazıldı 2026-12-10; kurgu kararı 2026-12-09, notlar/DEVIR_NOTU_2026-12-09.md §3)

**İlke (yön simetrisi).** Demet yönü ters çevrilince manyetik kuvvetler işaret değiştirir, elektrik kuvvetler
değiştirmez: CW(+g) ≡ CCW(−g). Kapalı yörüngenin neyi görüp neyi göremediğini bu tek ilke belirler.

**Merkez (v1'in özü korunur).** Kuadrupol kaçıklığı iki parçaya ayrılır:
- **Antisimetrik** (bir hücredeki iki kuadrupol zıt yönde): yönle işaret değiştirir, yörüngede güçlü görünür.
- **Simetrik** (aynı yönde): yaklaşık işaret değiştirmez, yörüngede 4–7 kat zayıf görünür; oran tan(μ/4)
  (β modülasyonu; v1'in "~100 kat"ı yanlıştı).
- EDM kanalında (D) tablo tersine döner: tamamen antisimetrik katkı iki demette aynıdır, ortak kanala gider,
  D'de söner. Spin simetrik parçayı yörüngedeki görünürlüğünün ~11 katı ağırlıkla görür (12 desen; madde 11).
  → Tek demet yörünge düzeltmesi yörüngeyi düzeltir ama sahte EDM'yi bırakır; iki demet alır.

**Simetrik tarafta saklanan öteki hatalar** ve onların araçları:
- BPM ofsetleri → başlangıç BBA'sı.
- Elektrostatik saptırıcı statik hataları → kuadrupol polarite çevirme (σ_d ≲ 5e-7 değilse).

**Görülebilen kısım** iki demet izleyiciyle BBA'lar arasında izlenip düzeltilir. Polarite çevirmeli şemada
izleyici polariteye bağlı kuadrupol değişimlerine karşı sınırı ~6 nm'den ~1 μm'ye çıkarır; çevirmesiz halkada
(σ_d ≲ 5e-7) tek başına yeterlidir.

**Konum.** İzleyici ikincil çıktıdır; merkez simetrik/antisimetrik ayrımı ve simetriğin EDM kanalındaki
ağırlığıdır. Polarite çevirme (Omarov, PRD 105, 032001) bir rakip değil, saptırıcı hataları için gereken araçtır.

**Kaçınılacaklar.** "Polarite çevirme gerekmez", "bireysel saptırıcı trimi", "toplam simetriği taşır, fark
kördür" (ham toplamda yanlış; yalnız √β normalizasyonuyla doğru) gibi test edilmemiş ya da geri çekilmiş genel
iddialar. "Bu başka makale olmuş" izlenimi verilmemeli.

## 2. Bölüm akışı (makale_v3_tr.tex ile aynı)

1. **Giriş** — sahte EDM; yön simetrisi ilkesi; v1'den ne kaldı, ne düzeltildi (kısa).
2. **Halka ve yöntem** — örgü, optik (Hakem B1), spin izleme, donmuş spin enerjisi, kanallar (§3).
3. **Yön simetrisi: yörünge neyi görür?**
   - İlke; simetrik/antisimetrik tanımları en başta (Hakem B2).
   - Sonuç 1: kaçıklık iki parçaya ayrılır, tan(μ/4), √β normalize toplam/fark (Hakem B3).
   - Sonuç 2: EDM kanalında simetrik parça ağır (madde 11).
   - Sonuç 3: BPM ofsetleri ve saptırıcı hataları simetrik tarafta.
   - Sonuç 4: saptırıcı hataları için polarite çevirme (Hakem A1).
   - Düzelticiler aynı ilkeyle ayrılır (Hakem A3); özet: iki taraf tablosu.
4. **İki demetle izleme** — algoritma (Hakem B4); polarite çevirmeli şemada rolü; tek polarite ve BPM montajı (ρ);
   uzun dalga (Hakem A2); başıboş alan.
5. **Bir haftalık işletme** — çevirmesiz (σ_d = 0) hafta; polarite çevirmeli birleşik senaryo (madde 12).
6. **Gereksinimler ve sonuç** — gereksinim tablosu.
- **Ekler** — A donmuş spin; B tan(μ/4) ve normalize toplam/fark türetmesi; C hakem eşlemesi; E kaynaklar ve
  reprodüksiyon.

## 3. Notasyon

| Sembol | Anlamı | Yerine geçtiği eski terimler |
|---|---|---|
| f | bir demetin donmuş spin enerjisindeki düşey spin dönme hızı, **hedef biriminde** (1 nrad/s ≙ 10⁻²⁹ e·cm) | f*, f_target |
| ± | kuadrupol polaritesi: + nominal, − çevrilmiş | flip, gs |
| D± = ½(f_CW − f_CCW) | **EDM kanalı**, tek polaritede (gerçek EDM burada) | C, tek kanal, odd |
| S± = ½(f_CW + f_CCW) | **ortak kanal** (EDM içermez; ortak trimle sıfırlanır) | S+, çift kanal, even |
| D̄ = ½(D₊ + D₋) | **kalan sahte EDM** (Omarov birleşimi; nihai büyüklük) | E |
| q, Δq | kuadrupol kaçıklığı; iki ölçüm arasındaki kayması | v, dm, dq |
| ε, φ | saptırıcı bağıl alan hatası; roll | |
| σ_d | statik saptırıcı hatası (rms; alan ve roll) | |
| ε_c | bütün saptırıcılara ortak alan kayması | ortak ε, dc |
| ρ, δ | BPM montaj katsayısı (0 sabit, 1 rijit); BPM–kuadrupol göreli kayması | |
| η | iki polarite arasında gradyan büyüklüğü farkı | |
| — | "tek demet izleyici", "iki demet izleyici" | E1–E4, T1, Adım-n, W1 |

Kurallar: her büyüklük ilk geçtiği yerde tanımlanır; birim her tabloda başlıkta bir kez yazılır; kod/dosya
adları ve test etiketleri ana metne girmez (ekte "reprodüksiyon" listesi olabilir).

## 4. Metinden çıkacaklar / küçülecekler

- Tek demet: yöntem olarak değil, tablolarda karşılaştırma satırı.
- Simetrik/antisimetrik: artık MERKEZ (§1; 2026-12-09 kurgu kararı). EDM kanalındaki parça tablosu (ss/sa/as/aa, D)
  ana metinde kalır; tek demet f kanal sayıları (v2) yalnız karşılaştırma cümlesi. İzdüşüm ayrıntıları ekte.
- Keşif süreci ("önce şunu sandık"): metinden çıkar; düzeltmeler cevap mektubuna.
- Sabit eşikli tek demet karşılaştırması, fark yaklaşımı (ΔR): eke ya da çıkar.
- Haftalık senaryo: çevirmesiz (σ_d = 0) halkanın D sonuçları kalır (bu durumda D nihai büyüklüktür);
  polarite çevirmeli durum birleşik senaryoda (madde 12).

## 5. Sabit girdiler

- Polarite ölçümleri arası süre: **≈20 dk** (Omarov: depolama ≈10³ s ≈ 17 dk; ardışık koşularda polarite
  çevrilir).
- 20 dk'da komşu kuadrupoller arası göreli kayma: ATL (A = 10⁻⁵ μm²/(s·m), L ≈ 12.5 m) → ~0.4 μm (tahmin);
  testlerde 0.3 μm kullanıldı.
- Hedef: 10⁻²⁹ e·cm ≙ 1 nrad/s.

## 6. İçerik soruları — cevaplar (2026-12-07)

1. **Ortak trimin ölçüm süresi** — sorun değil. Polarimetre bütçesi (notlar/cosy_polarimeter.md §4.3): tek dolumda
   (~10³ s) σ ≈ 9×10⁻⁷ rad/s → S, Omarov'un <10⁻⁶ rad/s eşiğinde dolumdan doluma geri beslemeyle tutulur; bizim
   kaçak sınırımız (~10⁻⁴ rad/s) ilk dolumda sağlanır. Aktüatör: S = 10⁻⁶ rad/s ↔ ortalama roll 3×10⁻¹³ rad ↔
   ortalama düşey alan 1.4×10⁻⁶ V/m ↔ 4 cm aralıkta ~6×10⁻⁸ V. Zorluk ölçümde değil, trimin çözünürlüğünde
   (Omarov'un tasarımı; ayrı trim plakaları).
2. **Saptırıcı sütunlu fit — SIFIR UZAYI (düzeltildi 2026-12-07).** BPM'ler kuadrupole bağlıyken (ρ=1) iki
   demetli [kuadrupol | saptırıcı] fit matrisinin 96 tekil değerinden **47'si ~10⁻⁵ (pratikte sıfır)**, iki
   düzlemde de. Rijit BPM demetin kuadrupol merkezine uzaklığını (u) okur; kuadrupoller saptırıcı kaymasının
   yarattığı yeni yola kayarsa hiçbir okuma değişmez. → Bağımsız saptırıcı hataları, ortalamaları dışında,
   hiçbir yörünge yöntemiyle (K-mod dahil) görülemez; bireysel trim ilke olarak yok; izleyici = kuadrupol +
   ortak sütun = okumalardaki bilginin tamamı. (Önceki "koşul sayısı 5.6×10³" hesabı yanlışlıkla ρ=0 ile
   yapılmıştı.) "Neden iki demet?" gerekçesi madde 4'tür (iki yörüngeyi birden geri getirir).
3. **"Kötü kestirilen yönler"** — doğru gerekçe: kalan saptırıcı hatası, kuadrupol düzeltmesiyle birlikte
   neredeyse sıfır kapalı yörünge bırakan bir bileşimdir; geometrik faz kapalı yörünge çarpımlarından geldiği
   için spin etkisi de küçüktür; doğrudan spin izlemesi doğrular (C = 0.010).
4. **İki demetin ölçümler arası testteki ~70 kat üstünlüğü** (σ_d = 10⁻⁵, 6 desen: tek demet 12.2, iki demet
   0.17) — simetrik bileşen DEĞİL, rijit kayma DEĞİL: tek demet artığından m=0,1 çıkarılınca 12.3, simetrik
   bileşen çıkarılınca 11 (teshis_izleyici_mekanizma). Belirleyici olan kapalı yörüngenin geri getirilmesi:
   düzeltmeden sonra kuadrupollerdeki yörünge değişimi tek demette 0.3–0.8 μm (CW'de daha büyük), iki demette
   0.07–0.09 μm; iki demetin farkı 0.19–0.29'a karşı 0.015 μm. Tek demet yalnız kendi BPM okumalarını sıfırlar;
   BPM'ler kayınca (δ) bu, yörüngeyi geri getirmekle aynı şey değildir ve diğer demetin yörüngesi hiç
   düzeltilmez. D̄ yörünge değişimlerine ve çarpımlarına bağlı olduğundan ~6× yörünge farkı ~70× D̄ farkı verir
   (yorum). → **Simetrik/antisimetrik paragrafı ana metinden çıkabilir; ek bölüme (4–7 kat formülü) gider.**
5. **σ_d = 0'da ortak kaymanın etkisi** — BBA sonrası kuadrupol artığıyla çarpım: q0 ölçeği 0 / 1 / 2 →
   D̄ = 0.005 / 3.1 / 6.2 (ortak Δε = 10⁻⁵). Yani saptırıcılar kusursuz olsa bile, 0.3 μm artıkla ortak kayma
   ≲3×10⁻⁶ olmalı ya da fitle ayarlanmalı.
6. **Ortak kaymayı tek demet de yakalar** — yörünge düzeyinde kestirim hatası: tek demet + tek ortak sütun
   ~7×10⁻⁹, tek demet tam fit ~1.3×10⁻⁸, iki demet tam fit ~5×10⁻⁸ (ε_c = 10⁻⁵; hata gürültüden değil %0.2
   gradyan model hatasından, kaymanın %0.1–0.5'i). Bu konuda iki demetin üstünlüğü yok.
7. **Birleşik senaryo** — onaylandı (revizyon/birlesik_senaryo.py). Tasarım sırasında çıkan bulgu
   (yörünge düzeyi, σ_d = 10⁻⁵, 4 desen, ATL + δ + ortak kayma 10⁻⁶/20 dk): ardışık koşular arası kuadrupol
   değişimi düzeltmesiz 0.52 μm; iki demet [kuadrupol + tek ortak saptırıcı sütunu] 0.08 μm; iki demet tam fit
   [kuadrupol + 48 saptırıcı sütunu] 0.42–0.59 μm (eşik 3e-3…1e-4) — tam fit ATL tipi (düşük harmonikli)
   kuadrupol kaymasını bağımsız saptırıcı kaymasından AYIRAMAZ (iki alt uzay 2–3° paralel yönler); bireysel
   trim gürültü ekler (1e-4 eşikte ~1e-6). Önceki saptırıcı testlerinin 5 μm saf simetrik deseni bunu
   göstermiyordu. Sonuç: izleyici = kuadrupol + ortak sütun; bağımsız saptırıcı kayması kendiliğinden ≲1e-8 /
   20 dk olmalı (r_i = 1e-7'de bu izleyici kaymayı kuadrupole yükleyip kötüleştirir: 0.77 μm). → Gereksinim
   tablosuna girer; "bireysel saptırıcı trimi" makalede yöntem olarak savunulmaz.
   DÜZELTME (sıfır uzayı, madde 2): "kötüleştirir" kuadrupol KONUMU ölçütüyle. Spin için anlamlı ölçüt demetin
   kuadrupol merkezine uzaklığı u: ardışık koşular arası Δu (iki demet, iki düzlem) izleyicisiz 7–11 μm, tek
   demet 0.24, iki demet 0.10 (r_i 1e-8) / 0.50 μm (1e-7). Saptırıcının kendi elektrik etkisinin spine zararı
   yalnız spin izlemesiyle bilinir.

8. **Yanlılık / varyans (antitetik) testi** (tests/teshis_yanlilik.py; kayma +Δ ve −Δ, izleyici yok;
   σ_d = 1e-5 12 desen, 3e-5 6 desen). Ayrıştırma: tek kısım O = ½[D̄(+Δ) − D̄(−Δ)] (rastgele), çift kısım
   B = ½[D̄(+Δ) + D̄(−Δ)] (yanlı).
   - Kuadrupol kayması 0.3 μm: rms O = 75 / 130; deney sonunda (÷√N, N = 4e4 çift) 0.37 / 0.65; |B| ≤ 0.12.
   - Bağımsız saptırıcı kayması 1e-7: rms O = 4.5 / 15; deney sonunda 0.02 / 0.08; |B| ≤ 0.09.
   - |B| ölçüm tabanı (kusursuz çevirme 0.02–0.05) düzeyinde; yanlılık çözülemiyor.
   **Sonuç:** ölçümler arası kaymalar sistematik değil, EK İSTATİSTİK GÜRÜLTÜ. Doğru kıyas çift başına polarimetre
   gürültüsü (≈ √N ≈ 200 × hedef). Satır 7'nin "1e-7 gereksinimi" düşer (izin verilen kayma kabaca ×10, doğrusal
   tahmin; büyük kaymada B'nin büyümesi sınanmadı). İzleyicinin rolü: istatistik verimi — σ_d ≲ 1e-5'te gereksiz,
   ≳ 3e-5'te süre kazandırır, ~1e-4'te önemli. Açık: gün içi birikimden / aynı yöne giden kaymalardan gelen
   yanlılık (birleşik senaryo ölçmeli; çıktı: gün ortalaması, çift başına değil).
   Harita: revizyon/nedensellik_haritasi.pdf.
   (Madde 9 bu maddenin "izleyicinin rolü" ve "açık" kısımlarını günceller.)

9. **Kayma büyüklüğü taraması ve mekanizma** (tests/teshis_genlik_tarama.py, tests/teshis_kayma_kendisi.py;
   σ_d = 1e-5, 6 desen; kaymalar gerçek rms ile; izleyici yok).
   - Ölçülen: çift başına doğrusal kısım O kuadrupolde 170/μm (0.26 / 0.85 / 2.55 μm → 43 / 144 / 433), saptırıcıda
     5.8 / 1e-7 (5.3 / 53 / 526); yönden bağımsız kısım B kuadrupolde ≈ 0.47 (Δ/μm)², saptırıcıda ≈ 3.3 (Δ/1e-6)².
   - **Mekanizma (doğrulandı):** B − taban = −½ D₊(Δ) — kaymanın kendi sahte EDM'sinin yarısı (6+6 desen, oran
     0.998–0.999, korelasyon 1.000). Neden: D₋ = −D₊ birebir ve D₊ durumun ikinci dereceden fonksiyonu;
     D̄ = ½[D₊(S0) − D₊(S0+Δ)] = −(S0, Δ çapraz terimi) − ½ D₊(Δ). Tek cümle: **çevirme iki koşuda ortak olanı
     siler; yalnız bir koşudaki kayma orada yeni bir statik hata gibi davranır.**
   - D₊(Δ) saf çapraz terimdir: saptırıcı kaymasında yalnız φ çevrilince D tam işaret değiştirir (6 desen,
     göreli fark ≤ 5×10⁻⁴; kuadrupolde x×y için aynısı eskiden biliniyordu). → ε ve φ (x ve y) kaymaları
     bağımsızsa B'nin desenler üzerinden ortalaması TAM sıfır; ilk 6 desende 5'inin aynı işaretli çıkması rastlantı.
   - Kaymanın hangi polarite koşusunda olduğu değişince (+ sonra − yerine − sonra +) kalan kısım O + B tam
     işaret değiştirir. Bu yüzden sınır kaymanın büyüklüğünden çok neye bağlı olduğuna bağlıdır:
     (1) rastgele (her çiftte farklı): söner; polarimetre gürültüsüne (≈200/çift) kuadrupolde ~1.2 μm, saptırıcıda
     ~3e-6 (/20 dk) eşitlenir; ATL 0.4 μm'de varyans +%12. (2) koşu sırasına bağlı (her çiftte aynı, ör. çevirme
     sonrası ısınma): +−−+ (ABBA) sırası tam söndürür; sıra hep +− olursa (3)'e döner. (3) polariteye bağlı
     (− koşusunda makine hep farklı): söndürülemez; 1 hedefe kuadrupolde 6 nm (izleyicisiz), iki demet izleyiciyle
     ~1 μm (190×; yalnız MEKANİK kayma için sınandı); saptırıcıda 2e-8 (elektrik alanı polariteye bağlamanın
     fiziksel yolu görülmüyor, tahmin).
   - Birikmiş kaçıklık 4.7 μm (izleyicisiz ~1 gün), η = 1e-4: |D̄| medyan 0.33 (maks 0.44); 0.3 μm'de 0.07.
     Kusursuz çevirmede 0.03 (taban).
   - **İzleyicinin rolü (güncel):** (i) polariteye bağlı kuadrupol kaymasına karşı tek koruma ve onu tespit eden
     tek araç; (ii) büyük σ_d'de istatistik verimi; (iii) η ile birlikte gün içi birikimi sınırlar. Beklenen
     rastgele kaymalarda ve σ_d ≲ 1e-5'te gerekli değil.
   - ~~Açık: kuadrupol manyetik merkezinin polariteyle kayması~~ **Sınandı** (tests/teshis_manyetik_merkez.py,
     2026-12-09; σ_d = 1e-5, 6 desen; − koşusunda manyetik merkez 0.28 μm rms kaymış, kuadrupol ve BPM yerinde;
     izleyici − koşusunun yörüngesini + koşusunun ters demetiyle karşılaştırır). |D̄| rms: izleyicisiz 43;
     izleyici ρ = 1 modeliyle (yanlış model) 3.9; doğru modelle (ρ = 0, BPM yerinde) tek çift 1.1; doğru model +
     çok çiftin ortalaması (kayma her çiftte aynı → ortalanabilir; 1 nm) 0.18 — mekanik kaymadaki 0.36 kadar iyi.
     → Polariteye bağlı manyetik kayma da izleyiciyle düzeltilir; şart: model BPM'in yerinde kaldığını bilmeli.
     Sınır 6 nm (izleyicisiz) → ~1.5 μm (doğrusal ölçek, tahmin) ≙ kuadrupol içi alan ~150 nT (2B/g).
   - Birleşik senaryo notu: birlesik_senaryo.py sırayı +−+− kuruyor; analizde hem (+,−) hem (−,+) komşu çiftleri
     kullanılmalı ya da sıra +−−+ yapılmalı, yoksa koşu sırasına bağlı kayma polariteye bağlı gibi görünür.
10. **Başıboş manyetik alan** (tests/teshis_basibos_alan.py, Mac 2026-12-08, 312 spin + 24 yörünge koşusu;
    sonuclar/MAC_OZET_v3.md; σ_d = 1e-5 desen 0–11 (B'de 0–5), σ_d = 0 desen 0–2; O = alanla doğrusal kısım,
    hedef biriminde, desenler üzerinden rms).
   - Yörünge doğrulaması (ideal örgü, 1 nT): N = 0 → 1.55 μm (Lee ve diğ. 1.45), N = 2 → 6.07 / 5.91 μm CW/CCW
     (Lee 6.84 / 7.07). Motorda N ≠ 0 hatası bu test için düzeltildi (af3d073; N = 0 yolu değişmedi).
   - **A, kuadrupol içi rastgele alan 1 nT rms** (= polariteye bağlı merkez kayması 2B/g = 9.5 nm rms): O = 2.06
     (σ_d = 0'da 0.008). Madde 9'daki 170/μm'den beklenen 1.6 ile tutarlı → **alan ≡ kayma eşdeğerliği
     doğrulandı**; 1 hedef için ≈ 0.5 nT rms (σ_d = 1e-5).
   - **C, düzelticilerin polariteyle eksik dönmesi κ = 1e-4** (κc ≈ 10 nm rms): O = 0.054 — aynı büyüklükte
     rastgele kaymadan ~40 kat küçük (neden incelenmedi). Önceki "κ ≲ 5e-5" tahminim fazla kötümserdi; doğrusal
     ölçekle 1 hedef κ ~ 2e-3 (tahmin).
   - **B, halka boyu radyal alan B_r = 1 nT·cos Nθ**, iki polaritede aynı, alanın yörüngesi DÜZELTİLMEDEN (Lee ve
     diğ. kurulumu): N = 0 → O = 0.23; **N = 2 → O = 90** (desenler −90, −149, 6, −21, −15, 133); σ_d = 0'da
     N = 2 → 0.08. Doğrusal kısım iki polaritede aynı işaretli (L₊ ≈ L₋, fark ≤ %10) → polarite ortalaması
     silmiyor; CW/CCW farkı da silmiyor. Yorum (doğrulanıyor): alanın düşey yörüngesi yönle işaret değiştirir
     (manyetik), polariteyle değiştirmez; saptırıcı hatasının yatay yörüngesi (elektrik) ikisiyle de değiştirmez;
     çarpımları EDM gibi davranır. N = 0 küçük, çünkü düzgün düşey kayma yatay yörüngeyle alan çevrelemez (yorum).
     Lee ve diğ. saptırıcı başına hata içermediği için bunu göremez.
   - Sınır (düzeltilmemiş alan, σ_d = 1e-5): 1 hedef için B_r'nin N = 2 bileşeni ≲ 10 pT (doğrusal ölçek, tahmin).
     Gerçek deneyde alan BBA ve yörünge düzeltmesi sırasında da var; asıl soru düzeltmeden sonra kalan.
   - **Doğrulandı** (tests/teshis_basibos_dogrulama.py, desen 0 ve 5, 48 koşu, Linux 2026-12-09):
     doğrusallık: B = 0.3 nT → O = −26.96 / 39.88 (beklenen −26.96 / 39.91). Mekanizma: yalnız ε (φ = 0) →
     tam O'nun 1.001 / 1.000 katı; yalnız φ (ε = 0) → −0.07 / −0.16 (σ_d = 0 düzeyi). → O tamamen
     **saptırıcı alan hatasının yatay yörüngesi × alanın düşey yörüngesi** çapraz teriminden geliyor.
   - **Yörünge düzeltilince** (tests/teshis_basibos_duzeltme.py + tests/teshis_basibos_cerceve.py, Linux
     2026-12-09, desen 0–5, σ_d = 1e-5, B_r = 1 nT·cos 2θ). Alan BBA ve düzeltme sırasında da var; "gerçek makine"
     (dG deseni 0.002) üzerinde düşey yörünge ölçülüp nominal model matrisleriyle TSVD (rcond 1e-4) ile 3 kez
     yinelemeli düzeltildi; BPM'ler ideal. Düşey yörünge rms (BPM'de; halka boyu parantezde), ham 3.7 μm:

     | Düzeltme | Kalan yörünge [μm] | O rms | Azalma |
     |---|---|---|---|
     | Düzeltmesiz | 3.7 (3.7) | 90 | — |
     | D1: saptırıcıda radyal-B, + polaritede bulunan ayar − polaritede aynen | +: 0.013 (0.047), −: 0.74 (0.73) | 0.93 | ~100× |
     | D1b: aynı düzeltici, tek ayar, sert kesme (~0.9 nT rms) | 0.37 (0.36) | 0.32 | ~280× |
     | D2: aynı düzeltici, her polaritede yeniden bulunur | 0.013→0.017* (0.047) | 0.23 | ~400× |
     | D3: kuadrupol içi dipol (≡ merkez kayması), polariteyle döner | 0.013 (0.011) | 0.16 | ~570× |
     | D4: düşey düzeltme yok; yatayda saptırıcı alan trimi ε'u siler | — | 0.10 | ~900× |

     (*radyal motorda aynı ayarla.) Düzeltme sonrası O kalan yörüngeyle orantılı değil: 0.36 μm'de 0.32,
     0.011 μm'de 0.16; ε'suz durum (D4) 0.10, ε'suz düzeltmesiz (σ_d = 0) 0.08. Yani düzeltmeden sonra ε × alan
     çapraz terimi, alanın ε'dan bağımsız katkıları düzeyine (~0.1–0.2/nT) iniyor (yorum).
   - **Model hatası bulundu ve düzeltildi:** varsayılan motor saptırıcı radyal-B düzelticisini (DEFL_BR) yay boyunca
     sabit global X yönünde uyguluyordu → ~%6.5 boyuna sızıntı → ε ile çarpılıp yörüngeden bağımsız YAPAY O ≈ 19
     (D1b ve D2'de aynı, çünkü polarite ortalamalı ayarları aynı). Yerel radyal düzelticiyle (-DDUZELTICI_RADYAL)
     D1b desen 0: −26.4 → −0.02. Tablodaki D1/D1b/D2 radyal motordandır; D3, D4 DEFL_BR kullanmaz. CLAUDE.md tuzak 11.
   - **Sınır (düzeltilmiş yörünge, σ_d = 1e-5, doğrusal ölçek, tahmin):** 1 hedef için B_r'nin N = 2 bileşeni
     ≲ 3–6 nT (D1b–D3); polarite başına yeniden düzeltme yapılmazsa (D1) ≲ 1.1 nT. Düzeltmesiz ≲ 10 pT'ydi.
     → Başıboş halka-boyu alan, yörünge her polaritede düzeltildiği sürece baskın sistematik değil; asıl risk
     kuadrupol içi polariteye bağlı alan (A: ≈ 0.5 nT rms, yani 2B/g kayması) olarak kalıyor.
   - Açık: N ≠ 2 harmonikleri düzeltmeyle (N = 2 en kötü durum, rezonansa yakın); BPM gürültüsü/ofseti dahil
     düzeltme; σ_d bağımlılığı (O ∝ σ_d beklenir, doğrulanmadı).

11. **EDM kanalında simetrik/antisimetrik spin ağırlığı** (tests/teshis_sim_antisim_spin.py; σ_d = 0,
    polarite +, 10 μm rms, D = ½(f_CW − f_CCW), nrad/s). Desen 0–3 Linux'ta (2026-12-09), 4–11 Mac v4'te
    (2026-12-10; sonuclar/MAC_OZET_v4.md). **12 desen.**
   - Parçalar (D rms; CCW yörünge, desen rms'lerinin ortalaması x/y μm; D rms / yörünge çarpımı ortalaması):
     tam 119 (53/68); ss 11.3 (11/13; 0.077); sa 49 (11/67; 0.063); as 100 (53/13; 0.16); aa 23 (53/67; 0.007).
     Bilineerlik: D(tam) − Σ parçalar ≤ 0.19 (12 desen).
   - **aa parçası EDM kanalında söner:** f_CW ≈ f_CCW (ör. 749/792, −1038/−1078) → ortak kanal S'ye gider. Yorum:
     iki yörünge de yönle işaret değiştirir, çarpımları değiştirmez. Simetrik içeren parçalar yörünge çarpımı
     başına aa'dan 9–23 kat ağır. D(ss)/D(aa) = 0.50, yörünge çarpımı oranı 0.046 → **dengesizlik 10.9**
     (desenler üzerinden bootstrap %16–84: 9.1–13.2). 4 desenle 6.9'du. (Tek demet f'de durum farklıydı: aa
     baskın — v2 kanal sayıları ve eski "antisimetrik ~37× baskın" bulgusu TEK DEMET içindi.)
   - **Düzeltme (BPM yere sabit, 1 μm gürültü, TSVD 1e-4):**
     - Tek demet → yörünge 1–2 μm, kalan kaçıklık 4.2 μm (3.8 sim / 1.8 antisim). D rms 8.4, |D| medyan 4.2,
       en büyük 20; 12 desenin 11'inde hedef üstü. Artığın yalnız simetrik parçası rms 11.6 (12/12 hedef üstü),
       yalnız antisimetrik parçası 0.31 (0/12). Parçaların D'si toplamınkinden büyük olabilir: çapraz terim.
     - İki demet → kalan kaçıklık 1.6–1.8 μm, D rms 0.08, en büyük 0.12 (0/12 hedef üstü).
   - → **v1'in merkez iddiası ("simetrik yörüngeye silik, spine güçlü; tek demet bırakır, iki demet alır") EDM
     kanalında doğrulandı.** Sınırlar: σ_d = 0, tek gürültü düzeyi (14 nm'de tek demet de tabana iner, v2).
     Madde 4 ile çelişmez: orada BPM kuadrupole bağlı (ρ = 1) ve σ_d = 1e-5 (saptırıcı çapraz terimi baskın).
   - İşlendi: makale_v3_tr.tex özet, §3.3 (Tablo 3), iki taraf tablosu, sonuç, Ek E.
   - Açık (yalnız hakem sorarsa): gürültü taraması (tek demetin hedefi aştığı eşik).

12. **Polarite çevirmeli birleşik senaryo** (birlesik_senaryo_v2.py; Mac v4, 2026-12-10; sonuclar/MAC_OZET_v4.md).
    Kurulum: 20 dk koşu, polarite her koşuda çevrilir, günde 72 koşu; statik saptırıcı hatası σ_d; koşular arası
    ATL, BPM–kuadrupol kayması δ (0.2 μm/√gün), saptırıcı bağımsız kayma r_i / 20 dk, ortak kayma 1e-6 / 20 dk
    (tahmin), η ~ N(0, 1e-4); ortalama roll her koşuda ortak trimle sıfırlanır; ρ = 1, 14 nm, model %0.2 hatalı.
    Spin üçlülerde (+, −, +): D̄_üçlü = ¼[D(+) + 2D(−) + D(+)] (zamanla doğrusal kayma söner). Günde 6 üçlü,
    4 desen; izleyici A (yok), B (tek demet), C (iki demet); desenler eşleştirilmiş (aynı kusur dizisi).

    | σ_d | İzleyici | üçlüden üçlüye rms | deney sonu (÷√4e4) | yanlılık (gün ort. ± s.h.) |
    |---|---|---|---|---|
    | 1e-5 | A | 44 | 0.22 | −0.2 ± 7.2 |
    | 1e-5 | B | 3.7 | 0.018 | +1.2 ± 0.6 |
    | 1e-5 | C | 4.2 | 0.021 | +1.0 ± 0.6 |
    | 1e-5, r_i = 1e-7 | C | 4.0 | 0.020 | +1.3 ± 0.5 |
    | 1e-6 | A | 4.4 | 0.022 | +0.3 ± 0.7 |
    | 1e-6 | C | 0.43 | 0.002 | +0.10 ± 0.06 |
    | 3e-5 | A | 132 | 0.66 | −1.3 ± 22 |
    | 3e-5 | C | 12.9 | 0.064 | +3.2 ± 2.0 |

   - Rastgele kısım sınırlayıcı değil (izleyicisiz bile deney sonunda ≤ 0.22). Sıraya bağlı kısım
     ½[D̄(+,−) − D̄(−,+)] her satırda rastgele dağılımın içinde.
   - Dağılım σ_d ile doğrusal (C: 0.43, 4.2, 12.9); izleyici ~10 kat küçültür; B ≈ C. Kalan, ikisinin de
     silemediği σ_d ile orantılı bir terim; saptırıcı hatası yörüngesi × koşular arası hareket olduğu düşünülüyor
     (yorum, doğrulanmadı). İki demet üstünlüğü (madde 9) polariteye bağlı değişim içindir; burada hareket rastgele.
   - **Yanlılık (4 desen):** C ile σ_d = 1e-6'da ≲ 0.2; σ_d = 1e-5'te +1.0 ± 0.6 (sıfırla da hedefle de uyumlu).
   - **Ek koşu, Mac v5 (2026-12-10; sonuclar/MAC_OZET_v5.md, birlesik_yanlilik.py):** σ_d = 1e-5, C, r_i = 1e-8,
     desen 0–19 (20 desen, 120 üçlü). Üçlüden üçlüye rms 4.7 (deney sonu 0.024).
     - Makineler üzerinden ortalama yanlılık **+0.02 ± 0.40** (bootstrap %95: −0.77…+0.80); %95 üst sınır ≲ 0.82.
       4 desendeki +1.0 dalgalanmaymış.
     - **Ama deney tek makinede yapılır:** desen başına gün ortalamaları kendi hatalarından fazla dağılıyor
       (Q = 52, serbestlik 19). Desenler arası gerçek dağılım τ_DL ≈ 0.7 (tahmin; desen başına 6 üçlü olduğundan
       kaba). Desen 8: −3.2 ± 0.6 (5σ); öteki desenler 3σ içinde.
     - → σ_d = 1e-5 tipik makinede hedefi karşılar, güvenlik payı yok. Yanlılık σ_d ile ~doğrusal (C, 4 desen:
       0.10, 1.0, 3.2) → σ_d ≲ 2e-6 en kötü deseni ~0.6'ya çeker (tahmin). σ_d = 1e-6'da ≲ 0.2.
     - İşlendi: makale §V (Tablo VII'ye 20 desen satırı, (iii) maddesi, "Bekliyor" kutusu kaldırıldı), Tablo VIII
       (gereksinimler), sonuç.
     - Açık (yalnız hakem sorarsa): tek makinedeki yanlılığın kaynağı; desen başına daha çok üçlüyle τ'yu daraltmak.
   - Platform: Linux'ta yeniden üretilen bir görev Mac'ten f'de ≤ 0.21 nrad/s (göreli < 1e-5) farklı; D'ye etkisi
     ~0.1, üçlü dağılımının (4.2) çok altında.

## 7. Bekleyen kararlar

- Başlık (sonra konuşulacak).
