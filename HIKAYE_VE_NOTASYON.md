# Revizyon v3 — hikâye ve notasyon (bağlayıcı)

Bu dosya, makalenin (İngilizce) ve Türkçe uzun sürümün yeniden yazımında **tek kaynak**tır. Metin buna göre
kurulur; buradan sapan her şey ya burada güncellenir ya da metinden çıkar. Tarih: 2026-12-07.

## 1. Ana fikir

> **Not (2026-12-09):** Kurgu "yön simetrisi"ne çevrildi (makale_v3_tr.tex; notlar/DEVIR_NOTU_2026-12-09.md §3):
> merkez yeniden v1'deki gibi simetrik/antisimetrik ayrışma; polarite çevirme saptırıcı hataları için bir araç.
> §1–2 bu kurguya göre HENÜZ yeniden yazılmadı; çelişki varsa taslak ve devir notu geçerlidir.

Omarov'un şeması (Ref. PRD 105, 032001: BBA + iki ters dönen demet + iki kuadrupol polaritesi) sahte EDM'yi
ideal bir halkada tam söndürür. Gerçek bir halkada söndürme, makinenin **iki polarite ölçümü arasında
değişmemesini** gerektirir; oysa kuadrupoller, BPM'ler ve saptırıcılar kayar. Bu çalışma her kaymanın söndürmeyi
ne kadar bozduğunu nicel olarak verir ve iki demetli bir kapalı yörünge izleyicisinin bunlardan hangisini ne
kadar düzelttiğini gösterir; düzeltilemeyenler nicel gereksinim olarak verilir.

PRD'nin açık bıraktığı yer: söndürmenin varsaydığı **ölçümler arası kararlılık**.

İzleyici, polarite çevirmenin alternatifi DEĞİLDİR; onun çalışmasının koşuludur.

## 2. Bölüm akışı

1. **Giriş** — sahte EDM, Omarov şeması, ideal halkada tam söndürme; soru: ölçümler arası değişim.
2. **Model ve ölçüm** — örgü, spin izleme, donmuş spin enerjisi; kanalların tanımı (§3); modelde söndürmenin
   tam olduğu: f_CW(−g) = f_CCW(+g).
3. **Yörünge izleyicisi** — tepki matrisleri (kuadrupol + saptırıcı sütunları), iki demetli fit, BPM montajı
   (ρ). İki demet neden gerekli: toplam/fark, 4–7 kat formülü (tek paragraf).
4. **Söndürmeyi bozan kusurlar** (çekirdek)
   - 4.1 Statik saptırıcı hataları → polarite çevirme zorunlu; söndürmeyi kaymalara duyarlı yapar (σ_d).
   - 4.2 Ölçümler arası kuadrupol kayması → iki demet izleyici ~150 kat; tek demet 3–4 kat.
   - 4.3 Saptırıcı kayması → ortak kayma: izleyici + ortak kaynak ayarı; bağımsız kayma: gereksinim;
     birinci mertebe ortalama roll: Omarov'un ortak trimi.
   - 4.4 BPM kayması → rijit montaj + doğru model.
   - 4.5 Gradyan tekrarlanabilirliği (η) → gereksinim.
   - Haftalık senaryo YALNIZ yörünge düzeyinde: kaçıklığın zamanla birikimi (birleşik senaryonun girdisi).
5. **Birleşik senaryo** — bütün kusurlar birlikte, polarite çevirme + izleyici.
6. **Sonuç** — gereksinimler tablosu (ne düzelir; ne kadar kararlılık gerekir).
- **Ekler** — 4–7 kat formülü ve "100 kat" düzeltmesi; fırlatma / donmuş spin; BBA.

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
- Simetrik/antisimetrik: yalnız §3'te iki demetin neden çalıştığını açıklayan tek paragraf; izdüşüm
  ayrıntıları ve kanal ayrışımı (ss/sa/as/aa) eke ya da çıkar.
- Keşif süreci ("önce şunu sandık"): metinden çıkar; düzeltmeler cevap mektubuna.
- Sabit eşikli tek demet karşılaştırması, fark yaklaşımı (ΔR): eke ya da çıkar.
- Haftalık senaryonun spin (D, tek polarite) sonuçları: çıkar; yörünge düzeyi kalır.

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

11. **EDM kanalında simetrik/antisimetrik spin ağırlığı** (tests/teshis_sim_antisim_spin.py, 2026-12-09; σ_d = 0,
    polarite +, 10 μm rms, desen 0–3, D = ½(f_CW − f_CCW), nrad/s).
   - Parçalar (D rms; CCW yörünge rms x/y μm): tam 140 (40/80); ss 11.5 (12/15); sa 75 (12/78); as 94 (39/15);
     aa 28 (39/78). Bilineerlik tam: D(tam) − Σ parçalar ≤ 0.024.
   - **aa parçası EDM kanalında söner:** f_CW ≈ f_CCW (ör. 749/792) → ortak kanal S'ye gider. Yorum: iki yörünge de
     yönle işaret değiştirir, çarpımları değiştirmez. Simetrik içeren parçalar yörünge çarpımı başına aa'dan 7–18 kat
     ağır. D(ss)/D(aa) = 0.42, yörünge çarpımı oranı 0.06 → **dengesizlik 6.9**: EDM kanalında simetrik parça
     yörüngedeki görünürlüğünün ~7 katı ağırlıkta. (Tek demet f'de durum farklıydı: aa baskın — v2 kanal sayıları ve
     eski "antisimetrik ~37× baskın" bulgusu TEK DEMET içindi.)
   - **Düzeltme (BPM yere sabit, 1 μm gürültü, TSVD 1e-4):** tek demet → yörünge 1–2 μm, kalan kaçıklık 4.3 μm
     (3.9 sim / 1.8 antisim), D rms 9.3 (hedefin 9 katı); artığın yalnız simetrik parçası 8.0, yalnız antisimetrik
     parçası 0.28. İki demet → kalan kaçıklık 1.5–1.9 μm, D rms 0.08.
   - → **v1'in merkez iddiası ("simetrik yörüngeye silik, spine güçlü; tek demet bırakır, iki demet alır") EDM
     kanalında doğrulandı.** Sınırlar: 4 desen, σ_d = 0, tek gürültü düzeyi (14 nm'de tek demet de tabana iner, v2).
     Madde 4 ile çelişmez: orada BPM kuadrupole bağlı (ρ = 1) ve σ_d = 1e-5 (saptırıcı çapraz terimi baskın).
   - Açık: 6–12 desen (hakem istatistik eleştirisi); gürültü taraması (tek demetin başarısız olduğu eşik).

## 7. Bekleyen kararlar

- Başlık (sonra konuşulacak).
