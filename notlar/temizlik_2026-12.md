# Repo temizliği — Aralık 2026

Tarih: 2026-12-08. Temizlik öncesi son commit: **af3d073** (dal `claude/brave-allen-92wn61`).
Silinen bir dosyayı geri getirmek için (repo kökünden):

```
git checkout af3d073 -- <dosya yolu>
```

Ölçüt: dosya etkin kod (revizyon betikleri ve onların import zinciri), etkin makale taslakları
(`makale_orbit_bastirma_en.tex`, `_en_v2.tex`, `_tr_v2_uzun.tex`, `cevap_mektubu_v2.tex`) ve
`HIKAYE_VE_NOTASYON.md` tarafından kullanılmıyorsa ve yalnız eski notlar ya da diğer silinenler ona
atıf yapıyorsa silindi. Kontrol: Python import kapanışı, LaTeX `\input`/`\includegraphics` listeleri,
dosya adı aramaları.

## 1. Taşınan: araştırma notları kökten `notlar/` klasörüne (33 dosya)

Kökte yalnız `README.md`, `CLAUDE.md`, `HIKAYE_VE_NOTASYON.md`, `review-1.md` kaldı. Notların içeriği
değişmedi. Notlara atıf yapan belgelerde ve kod yorumlarında yol `notlar/...` olarak güncellendi.

## 2. Silinen (39 dosya)

**Çöp ve bitmiş koşu talimatları (24):** LaTeX ara dosyaları (`revizyon/ek_rapor.*`,
`revizyon/firlatma_karsilastirma.*` için .aux/.log/.out/.toc); `run_all.sh` (var olmayan betikleri
çağırıyordu); `figür-betikleri/` (kökteki betiklerin kontrol kopyası); `*_en_v2_review.*`,
`*_en_v2_todo.*` (ana tex'i çağıran tek satırlık sarmalayıcılar ve PDF'leri); `fig_orbit_sigma.png`
(hiçbir tex kullanmıyordu); `MAC_PROMPT.md`, `MAC_PROMPT_v2.md`, `LAPTOP_PROMPT_v3.md`,
`OFIS_KOSULARI.md`, `SONRAKI_OTURUM_PROMPT.md`, `revizyon/laptop_v3.sh`, `revizyon/laptop_v4.sh`
(sonuç özetleri `revizyon/sonuclar/` içinde duruyor).

**Eski makale sürümleri (15):** `makale_trim_tr.tex` (şekilleri 2026-06'da silinmişti, derlenmiyordu);
k-mod BBA makalesi (`makale_kmod_bba.tex`, `makale_kmod_bba_pedagojik.tex`, `fig_kmod_*.png`,
`make_kmod_figures.py`, `ac_bba_systematics.py`); Türkçe ilk sürüm (`makale_orbit_bastirma.tex/.pdf/.md`,
`makale_orbit_bastirma_tr.tex/.pdf`).

Tam liste:

```
revizyon/ek_rapor.aux
revizyon/ek_rapor.log
revizyon/ek_rapor.out
revizyon/ek_rapor.toc
revizyon/firlatma_karsilastirma.aux
revizyon/firlatma_karsilastirma.log
revizyon/firlatma_karsilastirma.out
revizyon/firlatma_karsilastirma.toc
run_all.sh
figür-betikleri/README.md
figür-betikleri/analytic_kmod.py
figür-betikleri/make_orbit_figures.py
makale_orbit_bastirma_en_v2_review.tex
makale_orbit_bastirma_en_v2_review.pdf
makale_orbit_bastirma_en_v2_todo.tex
makale_orbit_bastirma_en_v2_todo.pdf
fig_orbit_sigma.png
MAC_PROMPT.md
MAC_PROMPT_v2.md
LAPTOP_PROMPT_v3.md
OFIS_KOSULARI.md
SONRAKI_OTURUM_PROMPT.md
revizyon/laptop_v3.sh
revizyon/laptop_v4.sh
makale_trim_tr.tex
makale_kmod_bba.tex
makale_kmod_bba_pedagojik.tex
fig_kmod_bpmcount.png
fig_kmod_linchpin.png
fig_kmod_obs.png
fig_kmod_sigma.png
fig_kmod_syst.png
make_kmod_figures.py
ac_bba_systematics.py
makale_orbit_bastirma.tex
makale_orbit_bastirma.pdf
makale_orbit_bastirma.md
makale_orbit_bastirma_tr.tex
makale_orbit_bastirma_tr.pdf
```

## 3. Dokunulmayan

- Eski araştırma hatları (klasik BBA betikleri, Fourier/LASSO rekonstrüksiyonu, `integrator2.*`,
  `diag_bbeat.py`, `fig_channels_gen.py`, `berry_data/` çekirdek uydurması, `drift_monitor/`):
  kullanıcı kararı bekliyor (sil / `arsiv/` / dokunma).
- `revizyon/`: v2 taslağının sayılarını ve şekillerini üreten adımlar (`adim*`, `donmus*`, `ek_*`,
  `firlatma*`) ve etkin koddan çağrılanlar. Yalnız LaTeX ara dosyaları silindi.
- Kökteki bazı eski görünen modüller etkin koddan çağrılıyor ve kaldı: `kusurlu_polarite.py` →
  `adim2_deflector.py` → `kmod_drivers/fast_est.py` → `ac_bba_linchpin.py` → `ac_bba_observability.py`,
  `analytic_kmod.py`, `build_response_matrix.py`; ayrıca `fourier_reconstruct.py`, `integrator.py`,
  `drift_monitor/fodo_lattice.py`, `R_d*.npy`.

Hazırlayan: Claude (Anthropic yapay zekâ asistanı).
