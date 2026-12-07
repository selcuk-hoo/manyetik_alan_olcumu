#!/usr/bin/env python3
"""teshis_genlik_tarama.py — Kayma büyüklüğü taraması: yöntemin sınırı ve izleyicinin gerekip gerekmediği.

teshis_yanlilik.py'nin devamı (orada yalnız kuadrupol 0.3 μm ve saptırıcı 1e-7 sınandı). Aynı antitetik yöntem:
ikinci (çevrilmiş polarite) koşu S0 + Δ ve S0 − Δ ile ölçülür;
  tek kısım O = ½[D̄(+Δ) − D̄(−Δ)] (kaymayla işaret değiştirir; deney ortalamasında ÷√N),
  çift kısım B = ½[D̄(+Δ) + D̄(−Δ)] (yönden bağımsız; ortalamayla gitmez = sistematik).
Kayma desenleri kusurlu_polarite.states ile aynı (dq_yok − S0, dd_yok − S0), yalnız büyüklükleri ölçeklenir.
σ_d = 1e-5, seed 0–5.
  A) kuadrupol kayması 1 ve 3 μm rms   (0.3 μm teshis_yanlilik'te)
  B) bağımsız saptırıcı kayması 1e-6 ve 1e-5 rms  (1e-7 teshis_yanlilik'te)
  C) gradyan farkı η = 1e-4 (çevrilmiş koşuda |g|(1+η)) + birikmiş kaçıklık: BBA artığı 0.3 μm yerine 5 μm
     (izleyicisiz ~bir günlük birikim); ayrıca aynı durumda kusursuz çevirme (taban) ve normal polarite.
Çıktı: sonuclar/teshis_genlik_tarama.jsonl.  Kullanım: python3 tests/teshis_genlik_tarama.py [işçi] ; ... ozet
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_genlik_tarama.jsonl")
KP = os.path.join(REV, "sonuclar", "kusurlu_polarite.jsonl")
YP = os.path.join(REV, "sonuclar", "teshis_yanlilik.jsonl")
SD = 1e-5
SEEDS = range(6)
N_CIFT = 4e4
AMP_Q = (1e-6, 3e-6)          # kuadrupol kayması rms [m] (temel desen 0.3 μm)
AMP_D = (1e-6, 1e-5)          # saptırıcı kayması rms (temel desen 1e-7)
ACC = 5e-6                    # birikmiş kaçıklık rms [m] (temel BBA artığı 0.3 μm)
ETA = 1e-4


def state(t):
    import kusurlu_polarite as K
    S = K.states(t["seed"], SD)
    q0x, q0y, ex, ey = S["S0"]
    if t["kind"] == "q":
        k = t["amp"] / 0.3e-6 * t["sign"]
        qx, qy, _, _ = S["dq_yok"]
        return q0x + k * (qx - q0x), q0y + k * (qy - q0y), ex, ey, -1.0
    if t["kind"] == "d":
        k = t["amp"] / 1e-7 * t["sign"]
        _, _, ex2, ey2 = S["dd_yok"]
        return q0x, q0y, ex + k * (ex2 - ex), ey + k * (ey2 - ey), -1.0
    # kind "eta": birikmiş kaçıklık — BBA artığı (q0 − düzeltici) 0.3 → 5 μm ölçeklenir
    import teshis_statik_saptirici as TS
    _, c = TS.state(t["seed"], SD)
    k = ACC / 0.3e-6
    qx = c["x"] + k * (q0x - c["x"]); qy = c["y"] + k * (q0y - c["y"])
    gs = {"plus": 1.0, "flip": -1.0, "eta": -(1.0 + ETA)}[t["run"]]
    return qx, qy, ex, ey, gs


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
    for s in SEEDS:
        for kind, amps in (("q", AMP_Q), ("d", AMP_D)):
            for a in amps:
                for sg in (1, -1):
                    for d in (-1, 1):
                        L.append(dict(kind=kind, amp=a, sign=sg, seed=s, direction=d))
        for run in ("plus", "flip", "eta"):
            for d in (-1, 1):
                L.append(dict(kind="eta", run=run, seed=s, direction=d))
    return L


def key(t):
    return json.dumps({a: t[a] for a in sorted(t) if a not in ("f_target", "w1")})


def ozet():
    D = lambda v: (v[1] - v[-1]) / 2
    base = {}
    for r in map(json.loads, open(KP)):
        base.setdefault((r["sig_d"], r["seed"], r["state"], r["gs"]), {})[r["direction"]] = r["f_target"]
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    g = {}
    for r in rows:
        k = (r["kind"], r.get("amp"), r.get("sign"), r.get("run"), r["seed"])
        g.setdefault(k, {})[r["direction"]] = r["f_target"]
    neg0 = {}
    for r in map(json.loads, open(YP)):
        if r["sig_d"] == SD:
            neg0.setdefault((r["row"], r["seed"]), {})[r["direction"]] = r["f_target"]
    print("σ_d = 1e-5, 6 desen, hedef biriminde. O: yönle işaret değiştiren kısım; B − taban: yönden bağımsız kısım")
    print(f"(taban = kusursuz çevirme). Deney sonunda O'nun katkısı rms(O)/√N, N = {N_CIFT:.0e}.\n")
    for kind, amps0, amps, st, lab, unit in (("q", 0.3e-6, AMP_Q, "dq_yok", "kuadrupol kayması", 1e6),
                                             ("d", 1e-7, AMP_D, "dd_yok", "bağımsız saptırıcı kayması", 1)):
        for a in (amps0,) + amps:
            O, B = [], []
            for s in SEEDS:
                p = base.get((SD, s, "S0", 1.0)); fl = base.get((SD, s, "S0", -1.0))
                if a == amps0:
                    plus = base.get((SD, s, st, -1.0)); minus = neg0.get(("dq" if kind == "q" else "dd", s))
                else:
                    plus = g.get((kind, a, 1, None, s)); minus = g.get((kind, a, -1, None, s))
                if not all(v and len(v) == 2 for v in (p, fl, plus, minus)):
                    continue
                Dp = (D(p) + D(plus)) / 2; Dm = (D(p) + D(minus)) / 2; Df = (D(p) + D(fl)) / 2
                O.append((Dp - Dm) / 2); B.append((Dp + Dm) / 2 - Df)
            if O:
                O, B = np.array(O), np.array(B)
                us = f"{a*unit:.3g} μm" if kind == "q" else f"{a:.0e}"
                print(f"{lab:28s} {us:>8s}: n={len(O)}  rms O = {np.sqrt(np.mean(O**2)):9.3g}  → deney {np.sqrt(np.mean(O**2))/np.sqrt(N_CIFT):8.3g}"
                      f"   |B−taban| medyan {np.median(np.abs(B)):8.3g}  maks {np.max(np.abs(B)):8.3g}")
        print()
    E = {"plus": [], "flip": [], "eta": []}; Dbar = {"flip": [], "eta": []}
    for s in SEEDS:
        v = {run: g.get(("eta", None, None, run, s)) for run in ("plus", "flip", "eta")}
        if all(x and len(x) == 2 for x in v.values()):
            for run in ("flip", "eta"):
                Dbar[run].append((D(v["plus"]) + D(v[run])) / 2)
            E["plus"].append(D(v["plus"]))
    if Dbar["eta"]:
        print(f"Birikmiş kaçıklık 5 μm, η = 1e-4 (n={len(Dbar['eta'])}): polarite çevirmeden |D| medyan {np.median(np.abs(E['plus'])):.3g};"
              f" kusursuz çevirme |D̄| {np.median(np.abs(Dbar['flip'])):.3g};  η ile |D̄| medyan {np.median(np.abs(Dbar['eta'])):.3g}"
              f" maks {np.max(np.abs(Dbar['eta'])):.3g}")
        print("  (karşılaştırma: BBA artığı 0.3 μm, η = 1e-4: |D̄| medyan 0.073 — kusurlu_polarite, 12 desen)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "ozet":
        ozet(); sys.exit()
    W = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 4
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS = [t for t in tasks() if key(t) not in done]
    print(len(TS), "görev", flush=True)
    with ProcessPoolExecutor(W) as pool:
        for r in pool.map(task, TS):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
