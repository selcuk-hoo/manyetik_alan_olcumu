#!/usr/bin/env bash
# mac_v3.sh — Üçüncü Mac turu: BAŞIBOŞ ALAN testleri (revizyon/tests/teshis_basibos_alan.py).
#   yörünge doğrulaması (24 kısa koşu) + spin: taban 60, A 60, C 48, B 144 = 312 görev.
#   Tahmini süre (tahmin): görev başına ~5–7 dk tek çekirdekte → -w 8 ile ~3.5–4.5 saat.
#   Kesilirse aynı komutla kaldığı yerden devam eder (biten görevler jsonl'den atlanır).
# Ne ölçülüyor: polariteyle dönmeyen manyetik alanın (kuadrupol içi rastgele 1 nT, düzeltici dönüş
#   kusuru κ = 1e-4, halka boyu 1 nT·cos Nθ) Omarov şemasında bıraktığı sahte EDM. Ayrıntı: betiğin başı.
#
# Kullanım (repo kökünden):   nohup bash revizyon/mac_v3.sh 8 > mac_v3.log 2>&1 &
#   argüman: işçi sayısı (varsayılan 8)
# İlerleme: tail -f mac_v3.log
set -u
W="${1:-8}"
BRANCH="claude/brave-allen-92wn61"
cd "$(dirname "$0")/.."            # repo kökü
ROOT="$(pwd)"
RES="revizyon/sonuclar/teshis_basibos_alan.jsonl"
RES_Y="revizyon/sonuclar/basibos_yorunge.jsonl"
OZ="revizyon/sonuclar/MAC_OZET_v3.md"
log() { echo "[$(date '+%d.%m %H:%M')] $*"; }

push() {   # sonuçları commit + push (4 deneme, artan bekleyiş)
  git add -f "$RES" "$RES_Y" "$OZ" 2>/dev/null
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
git pull -q origin "$BRANCH" || { log "HATA: git pull başarısız"; exit 1; }

# 2) derle ve doğrula (integrator_rev.py macOS'ta revizyon/integrator.dylib arar)
( cd revizyon && clang++ -O3 -shared -fPIC -std=c++17 integrator_rev.cpp -o integrator.dylib ) \
  || { log "HATA: integrator_rev derlenemedi"; exit 1; }
( cd revizyon && python3 -c "import integrator_rev, kusurlu_polarite, sahte_edm_donmus; import sys; sys.path.insert(0,'tests'); import teshis_basibos_alan" ) \
  || { log "HATA: import"; exit 1; }
[ -f revizyon/sonuclar/basibos_durumlar.json ] || { log "HATA: basibos_durumlar.json yok (git pull?)"; exit 1; }
log "derleme tamam"

# 3) periyodik push (her 2 saatte bir, arka planda)
( while true; do sleep 7200; cd "$ROOT" && push "başıboş alan ara sonuç"; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null' EXIT

# 4) yörünge doğrulaması (Lee ve diğ. Tablo III ile karşılaştırma; ~10–20 dk)
log "yörünge doğrulaması başlıyor"
( cd revizyon && python3 tests/teshis_basibos_alan.py yorunge -w "$W" ) | grep -v "t = \|target_quad" \
  || log "UYARI: yörünge hata ile bitti"
push "başıboş alan yörünge doğrulaması"

# 5) spin: önce taban, A, C (kuadrupol içi alan ve düzeltici), sonra B (halka boyu alan)
log "spin izlemesi başlıyor: taban + A + C (-w $W)"
( cd revizyon && python3 tests/teshis_basibos_alan.py -w "$W" --sadece taban,A,C ) | grep -v "t = \|target_quad" \
  || log "UYARI: taban/A/C hata ile bitti (yeniden çalıştır)"
push "başıboş alan taban+A+C"
log "spin izlemesi: B (-w $W)"
( cd revizyon && python3 tests/teshis_basibos_alan.py -w "$W" --sadece B ) | grep -v "t = \|target_quad" \
  || log "UYARI: B hata ile bitti (yeniden çalıştır)"
push "başıboş alan B"

# 6) özet
{
  echo "# Mac üçüncü tur — başıboş alan testleri"
  echo
  echo "Tarih: $(date '+%d.%m.%Y %H:%M'). Makine: $(hostname), $(sysctl -n hw.ncpu 2>/dev/null || nproc) çekirdek, -w $W. Betik: revizyon/mac_v3.sh."
  echo "Betik: revizyon/tests/teshis_basibos_alan.py. D = ½(f_CW − f_CCW), D̄ = ½(D₊ + D₋), hedef biriminde (1 = 1e-29 e·cm)."
  echo "Satır sayısı: $(wc -l < "$RES" 2>/dev/null || echo 0) / 312 spin, $(wc -l < "$RES_Y" 2>/dev/null || echo 0) / 24 yörünge."
  echo
  echo '```'
  ( cd revizyon && python3 tests/teshis_basibos_alan.py ozet )
  echo '```'
  echo
  echo "Hata/uyarı satırları (mac_v3.log):"
  grep -i "uyarı\|hata\|error\|nan\|traceback" "$ROOT/mac_v3.log" 2>/dev/null | head -20 || true
} > "$OZ"
push "Mac v3 özeti"
log "BİTTİ. Özet: $OZ"
