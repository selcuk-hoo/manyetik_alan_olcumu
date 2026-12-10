# Devir notu — 10 Aralık 2026 (9 Aralık notunun eki)

Hazırlayan: Claude (Anthropic yapay zekâ asistanı).
Bu not yalnız 9 Aralık notundan (`notlar/DEVIR_NOTU_2026-12-09.md`) bu yana DEĞİŞENLERİ verir. Çalışma kuralları,
kurgu kararı, tuzaklar ve sayı kaynakları için o not geçerlidir; çelişki varsa bu not geçerlidir.

---

## 0. Yeni oturumda ilk iş

1. **Çalışma dalı değişti:** `claude/trusting-albattani-330hq0`. `claude/brave-allen-92wn61`'in doğrudan devamıdır
   (o dalın bütün commit'lerini içerir). Mac de artık bu dala push ediyor.
2. Mac v5 sonucunu çek ve özetini oku:
   ```bash
   git pull origin claude/trusting-albattani-330hq0
   cat revizyon/sonuclar/MAC_OZET_v5.md
   cd revizyon && python3 birlesik_yanlilik.py ozet
   ```
   `ozet`, desen 0–3'ü (`birlesik_senaryo_v2.jsonl`) ve bütün `birlesik_yanlilik_*.jsonl` dosyalarını birlikte okur.
3. Sonucu §3'teki yerlere işle.

---

## 1. Bu oturumda biten işler

- **C testi 12 desen (Mac v4):** dengesizlik 10.9 (bootstrap %16–84: 9.1–13.2). Tek demet düzeltmesinden sonra
  D rms 8.4; 12 desenin 11'inde hedef üstü. İki demetle 0.08; 0/12. Ayrıntı HIKAYE §6 madde 11.
  İşlendi: taslak özet, §3.3 Tablo 3, iki taraf tablosu, sonuç, Ek E.
- **Birleşik senaryo v2 (Mac v4, 4 desen):** HIKAYE §6 madde 12 ve taslak §5'teki yeni Tablo 5.
  - Rastgele kısım sınırlayıcı değil.
  - B ≈ C, yani tek demet ile iki demet aynı.
  - Yanlılık (C) σ_d = 1e-6'da ≲ 0.2; σ_d = 1e-5'te +1.0 ± 0.6, sınırda.
- **HIKAYE §1–2 yön simetrisi kurgusuna göre yeniden yazıldı** (eski §5.2 işi). §4'teki iki madde de güncellendi.
- **Kullanıcı kararı (2026-12-10): "Makaleyi Türkçe yaz", makale (dergi) formatında; şekiller İngilizce kalsın.**
  `makale_v3_tr.tex` PRAB biçimine (revtex4-2, iki sütun, XeLaTeX + polyglossia) çevrildi; 9 sayfa. İçerik aynı.
  Değişenler: şekiller İngilizce asıllar (fig_v2_optics, fig_v2_modes, fig_orbit_cwccw); metindeki "Hakem A/B"
  etiketleri kaldırıldı; yayımlanmamış v2'ye atıf (bireysel trim cümlesi) çıkarıldı; v2'nin kaynakçası eklendi
  (v1 = arXiv:2608.04647 dahil); iki küçük satır içi tablo numaralı tabloya çevrildi (σ_d, polariteye bağlı kayma).
  Hakem eşlemesi ve "kaynaklar ve reprodüksiyon" ekleri makaleden çıkarılıp `notlar/makale_v3_tr_ekler.md`'ye
  taşındı. Yazar satırı yer tutucu: "Yazarlar (v2 ile aynı)". Eski article biçimi git geçmişinde (commit 87de1bf).
  Bir an Türkçe etiketli şekiller üretildi; kullanıcı istemedi, kaldırıldı (git geçmişinde).
  Derleme için ek paket: `apt-get install -y texlive-publishers texlive-science` (revtex, orcidlink).
  Bu bölümdeki article biçimi notları (13 sayfa vb.) eskidi.
- **Platform kontrolü:** Mac görevi Linux'ta yeniden üretildi. Fark f'de ≤ 0.21 nrad/s (göreli < 1e-5), önemsiz.
- **Bu konteynerde XeLaTeX yoktu, kuruldu:** `apt-get install -y texlive-xetex texlive-lang-european texlive-latex-extra fonts-dejavu`.
  Taslak artık 13 sayfa.

## 2. Koşan iş: Mac v5 (yanlılık ek koşusu)

- **Betik:** `revizyon/mac_v5.sh` → `revizyon/birlesik_yanlilik.py`. Fizik `birlesik_senaryo_v2.py` ile aynı.
- **Yapılandırma:** σ_d = 1e-5, izleyici C, r_i = 1e-8, desen 4–19.
  - 576 görev; 8 çekirdekte ~7 saat (tahmin). 2026-12-10'da başlatıldı.
  - Çıktı: `revizyon/sonuclar/birlesik_yanlilik_mac.jsonl`, özet `MAC_OZET_v5.md`.
- **Amaç:** σ_d = 1e-5'te yanlılığın 1 nrad/s'nin altında olup olmadığını ayırmak.
  - 20 desende standart hata ~0.3 (tahmin).
  - Hizmet ettiği yer: hakem A1/A3 ve makalede "σ_d ≲ 1e-5 yeterli" cümlesi.
- **Mac durursa,** aynı komutla kaldığı yerden sürer:
  ```bash
  nohup bash revizyon/mac_v5.sh 8 > mac_v5.log 2>&1 &
  ```
- **Bu konteynerde koşturmak gerekirse,** ayrı dosyaya yaz:
  ```bash
  cd revizyon && nohup python3 birlesik_yanlilik.py edm --desen 20-23 --out sonuclar/birlesik_yanlilik_kont.jsonl -w 4 > /tmp/yanlilik.log 2>&1 &
  ```
  Görev başına ~5.7 dk tek çekirdekte.

## 3. Mac v5 gelince güncellenecek yerler

- `makale_v3_tr.tex`:
  - §5 Tablo 5'e "$10^{-5}$, iki demet, 20 desen" satırı.
  - §5'in (iii) maddesi ve altındaki "Bekliyor" kutusunu kaldır.
  - Gereksinim tablosundaki "Saptırıcı statik hatası" satırı.
  - Gerekirse özet ve sonuç: σ_d gereksinimi.
- **Yorum kuralı:**
  - |yanlılık| + 2·s.h. < 1 → "σ_d ≲ 1e-5 yeterli".
  - Yanlılık 1'in üstünde ve anlamlı → gereksinim σ_d ≲ 3e-6 civarına iner (doğrusal ölçek, tahmin). Bu durumda
    nedenini anlamak için (B ≈ C; terim σ_d ile doğrusal) kullanıcıya sor, kendiliğinden yan test açma.
- HIKAYE §6 madde 12 ve bu notun §2'si.

## 4. Açık işler (öncelik sırasıyla)

1. Mac v5 sonucunu işle (§3).
2. **İngilizce v3 ve cevap mektubu** (kullanıcı şimdilik Türkçe makaleyi istedi; İngilizceye ancak sorulunca geç). `cevap_mektubu_v2.tex` eski çerçevede.
   - Çıkacak ifadeler: "removed in initial calibration", "individual deflector trims", "without polarity reversal".
   - Hakem eşlemesi `makale_v3_tr` Ek C'de.
   - revtex artık bu konteynerde kurulu (texlive-publishers); İngilizce v2 de derlenebilir (denenmedi).
3. Başlık kararı (HIKAYE §7).
4. Repo temizliği grup 4 kararı.
5. **Yalnız hakem sorarsa:** C testinde gürültü taraması; birleşik senaryoda B ≈ C artığının kaynağı; başıboş
   alanın açıkları.
