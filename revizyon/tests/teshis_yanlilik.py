#!/usr/bin/env python3
"""teshis_yanlilik.py — Yanlılık / varyans (antitetik) testi. Nedensellik haritası satır 2 ve 7.

Soru: polarite çiftleri arasındaki kaymanın bıraktığı kalan sahte EDM D̄ = ½(D₊ + D₋), deneyin ~4×10⁴ çiftlik
ortalamasında küçülür mü (rastgele işaretli) yoksa kalır mı (yanlı)?
Yöntem: kusurlu_polarite.py'nin aynı başlangıç durumu S0 ve aynı kayma Δ; ikinci (çevrilmiş polarite) koşu bir kez
S0 + Δ (mevcut ölçüm, kusurlu_polarite.jsonl), bir kez S0 − Δ (bu betik) ile ölçülür.
  tek kısım  O = ½[D̄(+Δ) − D̄(−Δ)] : kaymayla doğrusal, işareti kaymayla döner → deney ortalamasında ~1/√N küçülür
  çift kısım B = ½[D̄(+Δ) + D̄(−Δ)] : kaymanın işaretinden bağımsız → yanlılık (taban + Δ'da kuadratik terimler)
Satırlar (izleyici yok): 'dq' = kuadrupol kayması 0.3 μm rms (bağımsız); 'dd' = bağımsız saptırıcı kayması 1e-7 rms.
Kapsam: σ_d = 1e-5 (seed 0–11), 3e-5 (seed 0–5).  Deney ortalaması için N = 4×10⁴ çift (Omarov / Snowmass: 20 dk'lık
dolumlar, ~10⁸ s; tahmin).
Çıktı: sonuclar/teshis_yanlilik.jsonl.   Kullanım: python3 tests/teshis_yanlilik.py [işçi] ;  ... ozet
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_yanlilik.jsonl")
KP = os.path.join(REV, "sonuclar", "kusurlu_polarite.jsonl")
N_CIFT = 4e4
KAPSAM = [(1e-5, range(12)), (3e-5, range(6))]


def state_minus(sig_d, seed, row):
    import kusurlu_polarite as K
    S = K.states(seed, sig_d)
    q0x, q0y, ex, ey = S["S0"]
    if row == "dq":
        qx, qy, _, _ = S["dq_yok"]
        return 2 * q0x - qx, 2 * q0y - qy, ex, ey
    _, _, ex2, ey2 = S["dd_yok"]
    return q0x, q0y, 2 * ex - ex2, 2 * ey - ey2


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy, ex, ey = state_minus(t["sig_d"], t["seed"], t["row"])
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), -1.0)
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks():
    return [dict(sig_d=sd, seed=s, row=row, direction=d) for sd, ss in KAPSAM for s in ss
            for row in ("dq", "dd") for d in (-1, 1)]


def key(t):
    return (t["sig_d"], t["seed"], t["row"], t["direction"])


def ozet():
    base = {}
    for r in map(json.loads, open(KP)):
        base.setdefault((r["sig_d"], r["seed"], r["state"], r["gs"]), {})[r["direction"]] = r["f_target"]
    neg = {}
    for r in map(json.loads, open(OUT)):
        neg.setdefault((r["sig_d"], r["seed"], r["row"]), {})[r["direction"]] = r["f_target"]
    D = lambda v: (v[1] - v[-1]) / 2
    print("Hedef biriminde. O: tek (rastgele) kısım; B: çift (yanlı) kısım; taban: kusursuz çevirme D̄.")
    print("Deney sonucu ≈ |B| ± rms(O)/√N, N = 4e4 çift (√N = 200).\n")
    for sd, ss in KAPSAM:
        for row, st in (("dq", "dq_yok"), ("dd", "dd_yok")):
            O, Bv, F, P = [], [], [], []
            for s in ss:
                p = base.get((sd, s, "S0", 1.0)); plus = base.get((sd, s, st, -1.0)); fl = base.get((sd, s, "S0", -1.0))
                m = neg.get((sd, s, row))
                if not (p and plus and m and fl and len(p) == len(plus) == len(m) == len(fl) == 2):
                    continue
                Dp = (D(p) + D(plus)) / 2; Dm = (D(p) + D(m)) / 2; Df = (D(p) + D(fl)) / 2
                O.append((Dp - Dm) / 2); Bv.append((Dp + Dm) / 2); F.append(Df); P.append(Dp)
            if not O:
                continue
            O, Bv, F, P = map(np.array, (O, Bv, F, P))
            ad = {"dq": "kuadrupol kayması 0.3 μm", "dd": "bağımsız saptırıcı kayması 1e-7"}[row]
            print(f"σ_d={sd:.0e}, {ad}: n={len(O)}")
            print(f"   çift başına |D̄(+Δ)| medyan {np.median(np.abs(P)):.3g}")
            print(f"   tek kısım O: rms {np.sqrt(np.mean(O**2)):.3g}  → deney ortalamasında rms/√N = {np.sqrt(np.mean(O**2))/np.sqrt(N_CIFT):.2e}")
            print(f"   çift kısım B: değerler {np.round(Bv, 3)}")
            print(f"                 B − taban: {np.round(Bv - F, 3)}   (taban medyanı {np.median(np.abs(F)):.3g})")
            print(f"   |B|/|O| medyanı {np.median(np.abs(Bv) / np.abs(O)):.2g}\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ozet":
        ozet(); sys.exit()
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS = [t for t in tasks() if key(t) not in done]
    print(len(TS), "görev", flush=True)
    with ProcessPoolExecutor(W) as pool:
        for r in pool.map(task, TS):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
