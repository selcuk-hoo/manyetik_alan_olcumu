#!/usr/bin/env python3
"""teshis_basibos_dogrulama.py — Başıboş alan B testindeki N = 2 sonucunun sağlamlığı.

teshis_basibos_alan.py (Mac, 2026-12-08) halka boyu B_r = 1 nT·cos 2θ için σ_d = 1e-5'te alanla doğrusal kısmı
O = ½[D̄(+B) − D̄(−B)] rms 90 hedef buldu (6 desen: −89.9, −149.1, 6.5, −20.9, −14.8, 133.0); N = 0'da 0.23,
σ_d = 0'da 0.08. Doğrusal kısım iki polaritede aynı işaretli (L₊ ≈ L₋), bu yüzden polarite ortalaması silmiyor.
Bu betik iki şeyi sınar (desen 0 ve 5: en büyük |O|, zıt işaretli):
  L (doğrusallık): B = ±0.3 nT → beklenen O = 0.3 × (−89.9, 133.0) = (−27.0, 39.9).
  M (mekanizma)  : B = ±1 nT, (i) "eps": yalnız saptırıcı alan hatası ε (roll φ = 0; y düzlemindeki düzeltici
                   payı q0y'den çıkarıldı), (ii) "phi": yalnız roll φ (ε = 0; x düzeltici payı çıkarıldı).
                   Yorum (sınanan): O alanın düşey yörüngesi × ε'un yatay yörüngesi çapraz terimiyse (i) ≈ tam O,
                   (ii) ≈ 0.
Çıktı: sonuclar/teshis_basibos_dogrulama.jsonl.  Kullanım: python3 tests/teshis_basibos_dogrulama.py [-w İŞÇİ] | ozet
"""
import os, sys, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
import teshis_basibos_alan as BA

OUT = os.path.join(REV, "sonuclar", "teshis_basibos_dogrulama.jsonl")
SEEDS = (0, 5)
O_MAC = {0: -89.87, 5: 133.03}      # teshis_basibos_alan.jsonl, N = 2, σ_d = 1e-5, 1 nT


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    BA._alan(t["sign"] * t["amp"], 2)
    S = BA._st(1e-5, t["seed"])
    qx, qy, ex, ey = S["q0x"], S["q0y"], S["ex"], S["ey"]
    if t["test"] == "eps":
        ey = np.zeros_like(ey); qy = qy - S["cy"]
    elif t["test"] == "phi":
        ex = np.zeros_like(ex); qx = qx - S["cx"]
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), t["gs"])
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks():
    L = []
    for test, amp in (("L", 3e-10), ("eps", 1e-9), ("phi", 1e-9)):
        L += [dict(test=test, amp=amp, seed=s, sign=sg, gs=g, direction=d)
              for s in SEEDS for sg in (1, -1) for g in (1.0, -1.0) for d in (-1, 1)]
    return L


def key(t):
    return json.dumps({a: t[a] for a in sorted(t) if a not in ("f_target", "w1")})


def ozet():
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    g = {}
    for r in rows:
        g.setdefault((r["test"], r["seed"], r["sign"], r["gs"]), {})[r["direction"]] = r["f_target"]
    D = lambda v: (v[1] - v[-1]) / 2 if v and len(v) == 2 else None
    print("O = ½[D̄(+B) − D̄(−B)], D̄ = ½(D₊ + D₋), hedef biriminde; L± = polarite başına doğrusal kısım.")
    print("Karşılaştırma: tam durum, 1 nT (Mac): seed 0 → −89.87, seed 5 → +133.03\n")
    for test, lab, bek in (("L", "B = 0.3 nT, tam durum", 0.3), ("eps", "1 nT, yalnız ε (φ = 0)", None),
                           ("phi", "1 nT, yalnız φ (ε = 0)", None)):
        for s in SEEDS:
            v = {(sg, gs): D(g.get((test, s, sg, gs))) for sg in (1, -1) for gs in (1.0, -1.0)}
            if None in v.values():
                continue
            Lp = (v[(1, 1.0)] - v[(-1, 1.0)]) / 2; Lm = (v[(1, -1.0)] - v[(-1, -1.0)]) / 2
            O = (Lp + Lm) / 2
            ek = f"   beklenen {bek * O_MAC[s]:.2f}" if bek else f"   tam durumun {O / O_MAC[s]:.3f} katı"
            print(f"{lab:26s} seed {s}: L+ = {Lp:8.2f}  L- = {Lm:8.2f}  O = {O:8.2f}{ek}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="kos")
    ap.add_argument("-w", type=int, default=4)
    a = ap.parse_args()
    if a.komut == "ozet":
        ozet(); sys.exit()
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS_ = [t for t in tasks() if key(t) not in done]
    print(len(TS_), "görev", flush=True)
    with ProcessPoolExecutor(a.w) as pool:
        for r in pool.map(task, TS_):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
