#!/usr/bin/env bash
# mac_v5.sh — Beşinci Mac turu (2026-12-10): birleşik senaryonun yanlılık ek koşusu.
#
# Ne ölçülüyor: polarite çevirmeli şema, bütün kusurlar birlikte, σ_d = 1e-5, iki demet izleyici (C), r_i = 1e-8.
#   Mac v4'te (desen 0–3) gün ortalaması D̄ = +1.03 ± 0.62 nrad/s çıktı: hedef düzeyinde ama sıfırla da uyumlu.
#   Bu tur yeni desenler ekler (varsayılan 4–19, 16 desen); toplam 20 desende standart hata ~0.28'e iner (tahmin).
#   Hakem A1/A3 ve makale §5'teki "σ_d ≲ 1e-5 yeterli" cümlesi için.
# Fizik birlesik_senaryo_v2.py ile aynı; betik: revizyon/birlesik_yanlilik.py.
# Görev: desen başına 36 (6 üçlü × 3 koşu × 2 yön); 16 desen = 576 görev; -w 8 ile ~7 sa (görev başına ~6 dk, tahmin).
# Her 2 saatte bir ve sonda sonuçlar push edilir; durdurup aynı komutla yeniden başlatınca kaldığı yerden sürer.
#
# Kullanım (repo kökünden):   nohup bash revizyon/mac_v5.sh 8 > mac_v5.log 2>&1 &
#   1. argüman: işçi sayısı (varsayılan 8)
#   2. argüman: desen aralığı (varsayılan 4-19)
# İlerleme: tail -f mac_v5.log   |   Ara özet: cd revizyon && python3 birlesik_yanlilik.py ozet
set -u
W="${1:-8}"
DESEN="${2:-4-19}"
BRANCH="claude/trusting-albattani-330hq0"
cd "$(dirname "$0")/.."            # repo kökü
ROOT="$(pwd)"
RES="revizyon/sonuclar/birlesik_yanlilik_mac.jsonl"
OZ="revizyon/sonuclar/MAC_OZET_v5.md"
log() { echo "[$(date '+%d.%m %H:%M')] $*"; }

push() {   # sonuçları commit + push (4 deneme, artan bekleyiş)
  git add -f "$RES" "$OZ" 2>/dev/null
  git diff --cached --quiet && return 0
  git commit -q -m "test: $1 (Mac)" || return 0
  for i in 1 2 3 4; do
    git push -q origin "$BRANCH" && { log "push tamam"; return 0; }
    log "push başarısız, ${i}. deneme"; sleep $((2 ** i * 5))
    git pull -q --rebase origin "$BRANCH"
  done
  log "UYARI: push başarısız, sonuçlar yerelde commit'li"
}

# 1) güncelle (yeni dal: claude/trusting-albattani-330hq0; brave-allen'in devamı)
git fetch -q origin "$BRANCH" || { log "HATA: git fetch başarısız"; exit 1; }
git checkout -q "$BRANCH" 2>/dev/null || git checkout -q -b "$BRANCH" "origin/$BRANCH" \
  || { log "HATA: dala geçilemedi (yerel değişiklik var mı? git status)"; exit 1; }
git pull -q origin "$BRANCH" || { log "HATA: git pull başarısız"; exit 1; }

# 2) derle ve doğrula (integrator_rev.py macOS'ta revizyon/integrator.dylib arar)
( cd revizyon && clang++ -O3 -shared -fPIC -std=c++17 integrator_rev.cpp -o integrator.dylib ) \
  || { log "HATA: integrator_rev derlenemedi"; exit 1; }
( cd revizyon && python3 -c "
import sys; sys.path[:0] = ['.', 'tests']
import integrator_rev, kusurlu_polarite, birlesik_senaryo_v2, birlesik_yanlilik
print('import tamam')" ) || { log "HATA: import"; exit 1; }
log "derleme ve kontrol tamam; işçi: $W, desen: $DESEN"

# 3) periyodik push (her 2 saatte bir, arka planda)
( while true; do sleep 7200; cd "$ROOT" && push "Mac v5 ara sonuç"; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null' EXIT

# 4) koşu
( cd revizyon && python3 birlesik_yanlilik.py edm -w "$W" --desen "$DESEN" --out "sonuclar/birlesik_yanlilik_mac.jsonl" ) \
  | grep -v "t = \|target_quad" || log "UYARI: koşu hata ile bitti (aynı komutla yeniden çalıştır)"

# 5) özet
{
  echo "# Mac beşinci tur — birleşik senaryo yanlılık ek koşusu"
  echo
  echo "Tarih: $(date '+%d.%m.%Y %H:%M'). Makine: $(hostname), $(sysctl -n hw.ncpu 2>/dev/null || nproc) çekirdek, -w $W."
  echo "Betik: revizyon/mac_v5.sh, desen $DESEN. Birimler: nrad/s (1 nrad/s ≙ 1e-29 e·cm)."
  echo "Satır sayısı: $(wc -l < "$RES" 2>/dev/null || echo 0)."
  echo
  echo '```'
  ( cd revizyon && python3 birlesik_yanlilik.py ozet )
  echo '```'
  echo
  echo "Hata satırları (mac_v5.log):"
  grep -E "HATA|UYARI|Traceback|Error" "$ROOT/mac_v5.log" 2>/dev/null | head -20 || true
} > "$OZ"
push "Mac v5 özeti"
log "BİTTİ. Özet: $OZ"
