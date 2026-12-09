#!/usr/bin/env bash
# mac_v4.sh — Dördüncü Mac turu (2026-12-09):
#   (1) simetrik/antisimetrik spin testi 4 → 12 desen   (revizyon/tests/teshis_sim_antisim_spin.py; 144 görev kaldı)
#   (2) birleşik senaryo v2, polarite çevirmeli şema     (revizyon/birlesik_senaryo_v2.py)
#       gruplar: cekirdek (432 görev), stres (288), sigma (576) — öncelik sırasıyla
# Tahmini süre (tahmin; görev başına ~6 dk tek çekirdekte), -w 8 ile: (1) ~2 sa; (2) cekirdek ~5.5 sa, stres ~3.5 sa,
#   sigma ~7 sa. Toplam ~18 sa. Her bölüm bitince ve 2 saatte bir sonuçlar push edilir; istediğin yerde
#   durdurabilirsin (Ctrl-C ya da kill). Aynı komutla yeniden başlatınca biten görevleri atlar, kaldığı yerden sürer.
#
# Ne ölçülüyor:
#   (1) EDM kanalında (D = ½(f_CW − f_CCW)) simetrik bileşenin, yörüngedeki görünürlüğüne göre ağırlığı; tek demet ve
#       iki demet yörünge düzeltmesinden sonra kalan D. 4 desenle: ağırlık ~7 kat; tek demet 9.3, iki demet 0.08 nrad/s.
#   (2) Bütün kusurlar birlikte (statik saptırıcı hatası, yer hareketi, BPM kayması, saptırıcı kaymaları, gradyan farkı),
#       polarite her koşuda çevrilir; izleyici yok / tek demet / iki demet. Koşu sırası etkisi iki komşu çiftle
#       giderilir; çıktı: çiftten çifte rastgele dağılım ve desen başına gün ortalaması (yanlılık).
#
# Kullanım (repo kökünden):   nohup bash revizyon/mac_v4.sh 8 > mac_v4.log 2>&1 &
#   1. argüman: işçi sayısı (varsayılan 8; çekirdek sayısı kadar verilebilir)
#   2. argüman: birleşik senaryo grupları (varsayılan cekirdek,stres,sigma; ör. yalnız "cekirdek")
#   3. argüman: "atla1" verilirse (1) atlanır
# İlerleme: tail -f mac_v4.log   |   Ara özet: cd revizyon && python3 birlesik_senaryo_v2.py ozet
set -u
W="${1:-8}"
GRUPLAR="${2:-cekirdek,stres,sigma}"
ATLA1="${3:-}"
BRANCH="claude/brave-allen-92wn61"
cd "$(dirname "$0")/.."            # repo kökü
ROOT="$(pwd)"
RES1="revizyon/sonuclar/teshis_sim_antisim_spin.jsonl"
RES2="revizyon/sonuclar/birlesik_senaryo_v2.jsonl"
OZ="revizyon/sonuclar/MAC_OZET_v4.md"
log() { echo "[$(date '+%d.%m %H:%M')] $*"; }

push() {   # sonuçları commit + push (4 deneme, artan bekleyiş)
  git add -f "$RES1" "$RES2" "$OZ" 2>/dev/null
  git diff --cached --quiet && return 0
  git commit -q -m "test: $1 (Mac)" || return 0
  for i in 1 2 3 4; do
    git push -q origin "$BRANCH" && { log "push tamam"; return 0; }
    log "push başarısız, ${i}. deneme"; sleep $((2 ** i * 5))
    git pull -q --rebase origin "$BRANCH"
  done
  log "UYARI: push başarısız, sonuçlar yerelde commit'li"
}

# 1) güncelle
git checkout -q "$BRANCH" 2>/dev/null || true
git pull -q origin "$BRANCH" || { log "HATA: git pull başarısız"; exit 1; }

# 2) derle ve doğrula (integrator_rev.py macOS'ta revizyon/integrator.dylib arar)
( cd revizyon && clang++ -O3 -shared -fPIC -std=c++17 integrator_rev.cpp -o integrator.dylib ) \
  || { log "HATA: integrator_rev derlenemedi"; exit 1; }
( cd revizyon && python3 -c "
import sys; sys.path[:0] = ['.', 'tests']
import integrator_rev, kusurlu_polarite, sahte_edm_donmus, teshis_sim_antisim_spin, birlesik_senaryo_v2
print('import tamam')" ) || { log "HATA: import"; exit 1; }
( cd revizyon && python3 birlesik_senaryo_v2.py plan ) || { log "HATA: birleşik senaryo planı"; exit 1; }
log "derleme ve kontrol tamam; işçi: $W, gruplar: $GRUPLAR"

# 3) periyodik push (her 2 saatte bir, arka planda)
( while true; do sleep 7200; cd "$ROOT" && push "Mac v4 ara sonuç"; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null' EXIT

# 4) simetrik/antisimetrik spin testi, 12 desen
if [ "$ATLA1" != "atla1" ]; then
  log "(1) sim/antisim spin testi başlıyor (-w $W)"
  ( cd revizyon && python3 tests/teshis_sim_antisim_spin.py -w "$W" ) | grep -v "t = \|target_quad" \
    || log "UYARI: sim/antisim testi hata ile bitti (yeniden çalıştır)"
  push "sim/antisim spin testi 12 desen"
fi

# 5) birleşik senaryo v2, grup grup
IFS=',' read -ra GL <<< "$GRUPLAR"
for g in "${GL[@]}"; do
  log "(2) birleşik senaryo: grup $g (-w $W)"
  ( cd revizyon && python3 birlesik_senaryo_v2.py edm -w "$W" --grup "$g" ) | grep -v "t = \|target_quad" \
    || log "UYARI: birleşik senaryo $g hata ile bitti (yeniden çalıştır)"
  push "birleşik senaryo v2 $g"
done

# 6) özet
{
  echo "# Mac dördüncü tur — sim/antisim spin (12 desen) ve birleşik senaryo v2"
  echo
  echo "Tarih: $(date '+%d.%m.%Y %H:%M'). Makine: $(hostname), $(sysctl -n hw.ncpu 2>/dev/null || nproc) çekirdek, -w $W."
  echo "Betik: revizyon/mac_v4.sh. Birimler: nrad/s (1 nrad/s ≙ 1e-29 e·cm)."
  echo "Satır sayısı: $(wc -l < "$RES1" 2>/dev/null || echo 0) / 216 (sim/antisim), $(wc -l < "$RES2" 2>/dev/null || echo 0) / 1296 (birleşik, üç grup)."
  echo
  echo "## (1) Simetrik/antisimetrik spin testi"
  echo '```'
  ( cd revizyon && python3 tests/teshis_sim_antisim_spin.py ozet )
  echo '```'
  echo
  echo "## (2) Birleşik senaryo v2"
  echo '```'
  ( cd revizyon && python3 birlesik_senaryo_v2.py ozet )
  echo '```'
  echo
  echo "Hata/uyarı satırları (mac_v4.log):"
  grep -i "uyarı\|hata\|error\|nan\|traceback" "$ROOT/mac_v4.log" 2>/dev/null | head -20 || true
} > "$OZ"
push "Mac v4 özeti"
log "BİTTİ. Özet: $OZ"
