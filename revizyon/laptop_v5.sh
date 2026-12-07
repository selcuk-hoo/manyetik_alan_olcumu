#!/usr/bin/env bash
# laptop_v5.sh — Beşinci tur: BİRLEŞİK SENARYO (revizyon/birlesik_senaryo.py; HIKAYE_VE_NOTASYON.md §5, §6.7).
# 36 yapılandırma × 24 spin izlemesi = 864 görev (~9 saat, 10 işçi). Kesilirse aynı komutla devam eder.
# Tasarım ve varsayımlar: birlesik_senaryo.py başındaki açıklama.
#
# Kullanım (repo kökünden):   nohup bash revizyon/laptop_v5.sh 10 > laptop_v5.log 2>&1 &
#   argüman: işçi sayısı (varsayılan 10)
# İlerleme: tail -f laptop_v5.log
set -u
W="${1:-10}"
BRANCH="claude/brave-allen-92wn61"
cd "$(dirname "$0")/.."            # repo kökü
ROOT="$(pwd)"
RES="revizyon/sonuclar/birlesik_senaryo.jsonl"
log() { echo "[$(date '+%d.%m %H:%M')] $*"; }

push() {   # sonuçları commit + push (4 deneme, artan bekleyiş)
  git add -f "$RES" revizyon/sonuclar/birlesik_senaryo_lin.json revizyon/sonuclar/LAPTOP_OZET_v5.md 2>/dev/null
  git diff --cached --quiet && return 0
  git commit -q -m "test: $1 (laptop)" || return 0
  for i in 1 2 3 4; do
    git push -q origin "$BRANCH" && { log "push tamam"; return 0; }
    log "push başarısız, ${i}. deneme"; sleep $((2 ** i * 5))
    git pull -q --rebase origin "$BRANCH"
  done
  log "UYARI: push başarısız, sonuçlar yerelde commit'li"
}

# 1) güncelle (yerelde aynı adlı izlenmeyen .npy varsa yedekle)
mkdir -p ~/npy_yedek
for f in R_dx_1.npy R_dy_1.npy R_dx_cw.npy R_dy_cw.npy revizyon/sonuclar/D_*.npy revizyon/sonuclar/Rtrue_*_g20.npy; do
  [ -f "$f" ] && ! git ls-files --error-unmatch "$f" >/dev/null 2>&1 && mv "$f" ~/npy_yedek/ && log "yedeklendi: $f"
done
git pull -q origin "$BRANCH" || { log "HATA: git pull başarısız"; exit 1; }

# 2) derle ve doğrula
bash build_integrator.sh >/dev/null || { log "HATA: build_integrator.sh"; exit 1; }
( cd revizyon && g++ -O3 -shared -fPIC -std=c++17 integrator_rev.cpp -o lib_integrator_rev.so ) \
  || { log "HATA: integrator_rev derlenemedi"; exit 1; }
( cd revizyon && python3 -c "import integrator_rev, kusurlu_polarite, birlesik_senaryo" ) || { log "HATA: import"; exit 1; }
log "derleme tamam"

# 3) periyodik push (her 2 saatte bir, arka planda)
( while true; do sleep 7200; cd "$ROOT" && push "birleşik senaryo ara sonuç"; done ) &
PUSHER=$!
trap 'kill $PUSHER 2>/dev/null' EXIT

# 4) Birleşik senaryo: önce yörünge düzeyi (hızlı), sonra spin
( cd revizyon && python3 birlesik_senaryo.py lin | tail -5 )
log "spin izlemesi başlıyor (-w $W)"
( cd revizyon && python3 birlesik_senaryo.py edm -w "$W" ) | grep -v "t = \|target_quad" || log "UYARI: edm hata ile bitti (yeniden çalıştır)"
push "birleşik senaryo"

# 6) özet
{
  echo "# Laptop beşinci tur — birleşik senaryo"
  echo
  echo "Tarih: $(date '+%d.%m.%Y %H:%M'). Makine: $(hostname), $(nproc) çekirdek, -w $W. Betik: revizyon/laptop_v5.sh."
  echo "Betik: revizyon/birlesik_senaryo.py. D̄ = ½(D₊ + D₋), D = ½(f_CW − f_CCW), hedef biriminde."
  echo
  echo '```'
  ( cd revizyon && python3 birlesik_senaryo.py ozet )
  echo '```'
  echo
  echo "Hata/uyarı satırları (laptop_v5.log):"
  grep -i "uyarı\|hata\|error\|nan" "$ROOT/laptop_v5.log" 2>/dev/null | head -20 || true
} > revizyon/sonuclar/LAPTOP_OZET_v5.md
push "laptop v5 özeti"
log "BİTTİ. Özet: revizyon/sonuclar/LAPTOP_OZET_v5.md"
