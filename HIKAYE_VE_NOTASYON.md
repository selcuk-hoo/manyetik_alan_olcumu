# Revizyon v3 — hikâye ve notasyon (bağlayıcı)

Bu dosya, makalenin (İngilizce) ve Türkçe uzun sürümün yeniden yazımında **tek kaynak**tır. Metin buna göre
kurulur; buradan sapan her şey ya burada güncellenir ya da metinden çıkar. Tarih: 2026-12-07.

## 1. Ana fikir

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

## 6. Yeniden yazımdan önce kapatılacak içerik soruları

1. Ortak trimin ölçüm süresi: S'yi <10⁻⁶ rad/s'ye kilitlemek polarimetreyle ne kadar sürer? (cosy_polarimeter.md)
2. Saptırıcı sütunlarıyla fit: 96 bilinmeyen / 96 okuma (düzlem başına, iki demet) — kare ama kötü koşullu;
   TSVD'nin neyi kestiğini ve bunun spin için ne anlama geldiğini açıkça yaz.
3. "Kötü kestirilen yönler yörüngeye az etki eder" cümlesi: gerekçe spin sonuçlarına dayanmalı.
4. İki demetin koşular arası testte tek demetten neden ~50 kat iyi olduğu: mekanizma (simetrik bileşen mi?)
   kontrol edilecek; §3'teki paragrafın kalıp kalmayacağı buna bağlı.
5. σ_d = 0'da ortak kaymanın küçük etkisinin kaynağı.
6. Ortak kaymayı tek demet de yakalıyor mu?
7. Birleşik senaryonun tanımı (§5): Δt = 20 dk; kuadrupol ATL, BPM δ, bağımsız + ortak saptırıcı kayması,
   η, σ_d taraması; izleyici ve ortak kaynak ayarı açık; çıktı D̄.

## 7. Bekleyen kararlar

- Başlık (sonra konuşulacak).
