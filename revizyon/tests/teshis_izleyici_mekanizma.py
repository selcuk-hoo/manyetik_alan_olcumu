#!/usr/bin/env python3
"""teshis_izleyici_mekanizma.py — HIKAYE_VE_NOTASYON.md §6 soru 4 ve 5.

Soru 4: Ölçümler arası kuadrupol kayması testinde (kusurlu_polarite) iki demet izleyici tek demetten ~50 kat
iyi. Yörünge düzeyinde tek demetin artığı ağırlıkla halkanın rijit kaymasında (m=0,1; özellikle yatay m=1),
iki demetinki ise küçük. Hipotez: zararlı olan rijit kayma (demet saptırıcılara göre yer değiştirir; ortak alan
kaymasına benzer), simetrik bileşen değil. Test (σ_d = 1e-5, seed 0–5, çevrilmiş polaritede ikinci koşu):
  dq_E2_rijitsiz : tek demet artığından m=0,1 bileşenleri çıkarılır
  dq_E2_simsiz   : tek demet artığından (m=0,1 dışındaki) simetrik bileşen çıkarılır
D̄ = ½(D₊ + D₋), D₊ kusurlu_polarite.jsonl'daki S0 ölçümünden.
Soru 5: σ_d = 0'da ortak alan kayması 1e-5 → D̄ ≈ 2.9. Hipotez: BBA sonrası kuadrupol artığı q0 ile çarpım.
Test (seed 0–1): q0 ölçeği 0 ve 2 (normal = 1); her ölçek için iki polarite ölçülür.
Çıktı: sonuclar/teshis_izleyici_mekanizma.jsonl.  Kullanım: python3 tests/teshis_izleyici_mekanizma.py [işçi]
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_izleyici_mekanizma.jsonl")
NQ = 48
W = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4


def projectors():
    th = 2 * np.pi * np.arange(NQ) / NQ
    B = np.column_stack([np.ones(NQ), np.cos(th), np.sin(th)])
    Pr = B @ np.linalg.pinv(B)
    Ps = np.zeros((NQ, NQ))
    for c in range(24):
        v = np.zeros(NQ); v[2 * c] = v[2 * c + 1] = 1 / np.sqrt(2); Ps += np.outer(v, v)
    return Pr, Ps


def state(t):
    import kusurlu_polarite as K
    if t["soru"] == 4:
        S = K.states(t["seed"], 1e-5)
        q0x, q0y, ex, ey = S["S0"]
        qx, qy, _, _ = S["dq_E2"]
        Pr, Ps = projectors(); I = np.eye(NQ)
        out = []
        for q, q0 in ((qx, q0x), (qy, q0y)):
            r = q - q0                                   # Δq − kestirim (ikinci koşudaki artık, S0'a göre)
            # S0'a göre fark = dq − est; ikinci koşudaki kuadrupol = q0 + (dq − est)
            if t["durum"] == "dq_E2_rijitsiz":
                r = r - Pr @ r
            else:
                rr = r - Pr @ r; r = r - Ps @ rr
            out.append(q0 + r)
        return out[0], out[1], ex, ey, -1.0
    # soru 5: σ_d = 0, q0 ölçeklenir
    S = K.states(t["seed"], 0.0)
    q0x, q0y, ex, ey = S["S0"]
    k = t["olcek"]
    if t["kos"] == "S0":
        return k * q0x, k * q0y, ex, ey, 1.0
    return k * q0x, k * q0y, ex + 1e-5, ey, -1.0


def key(t):
    return json.dumps({a: t[a] for a in sorted(t)})


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy, ex, ey, gs = state(t)
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), gs)
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks():
    L = []
    for s in range(6):
        for dur in ("dq_E2_rijitsiz", "dq_E2_simsiz"):
            for d in (-1, 1):
                L.append(dict(soru=4, durum=dur, seed=s, direction=d))
    for s in range(2):
        for k in (0.0, 2.0):
            for kos in ("S0", "dc5"):
                for d in (-1, 1):
                    L.append(dict(soru=5, olcek=k, kos=kos, seed=s, direction=d))
    return L


def ozet():
    rows = [json.loads(l) for l in open(OUT)]
    kp = os.path.join(REV, "sonuclar", "kusurlu_polarite.jsonl")
    base = {}
    for r in map(json.loads, open(kp)):
        base.setdefault((r["sig_d"], r["seed"], r["state"], r["gs"]), {})[r["direction"]] = r["f_target"]
    D = lambda v: (v[1] - v[-1]) / 2
    print("Soru 4 (σ_d = 1e-5): D̄ = ½|D₊ + D₋|")
    for dur in ("dq_E2", "dq_E4", "dq_E2_rijitsiz", "dq_E2_simsiz"):
        E = []
        for s in range(6):
            p = base.get((1e-5, s, "S0", 1.0))
            if dur in ("dq_E2", "dq_E4"):
                m = base.get((1e-5, s, dur, -1.0))
            else:
                m = {r["direction"]: r["f_target"] for r in rows if r["soru"] == 4 and r["durum"] == dur and r["seed"] == s}
            if p and m and len(p) == 2 and len(m) == 2:
                E.append(abs(D(p) + D(m)) / 2)
        if E:
            print(f"  {dur:16s} n={len(E)} medyan {np.median(E):.3g}  {np.round(E, 3)}")
    print("Soru 5 (σ_d = 0, ortak Δε 1e-5): D̄ q0 ölçeğine karşı (1 = kusurlu_polarite)")
    for k in (0.0, 1.0, 2.0):
        E = []
        for s in range(2):
            if k == 1.0:
                p = base.get((0.0, s, "S0", 1.0)); m = base.get((0.0, s, "dc5_yok", -1.0))
            else:
                p = {r["direction"]: r["f_target"] for r in rows if r["soru"] == 5 and r["olcek"] == k and r["kos"] == "S0" and r["seed"] == s}
                m = {r["direction"]: r["f_target"] for r in rows if r["soru"] == 5 and r["olcek"] == k and r["kos"] == "dc5" and r["seed"] == s}
            if p and m and len(p) == 2 and len(m) == 2:
                E.append(abs(D(p) + D(m)) / 2)
        if E:
            print(f"  q0 ölçeği {k}: {np.round(E, 3)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ozet":
        ozet(); sys.exit()
    done = set()
    if os.path.exists(OUT):
        done = {key({a: v for a, v in r.items() if a not in ("f_target", "w1")}) for r in map(json.loads, open(OUT))}
    TS = [t for t in tasks() if key(t) not in done]
    print(len(TS), "görev", flush=True)
    with ProcessPoolExecutor(W) as pool:
        for r in pool.map(task, TS):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
