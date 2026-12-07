#!/usr/bin/env python3
"""teshis_kayma_kendisi.py — Yönden bağımsız kısım B nereden geliyor? Mekanizma testi.

Hipotez: polarite çevirme iki koşuda ORTAK olan her şeyi siler; yalnız ikinci koşuda bulunan kayma Δ, o koşuya
eklenmiş yeni bir statik hata gibi davranır. Modelde D₋(S) = −D₊(S) birebir ve D₊ durumun (kuadrupol konumu,
saptırıcı hatası) ikinci dereceden fonksiyonu ise
    D̄(±Δ) = ½[D₊(S0) − D₊(S0 ± Δ)] = ∓ (S0 ile Δ'nın çapraz terimi) − ½ D₊(Δ)
yani  O = çapraz terim (S0'a bağlı, Δ ile doğrusal)  ve  B − taban = −½ D₊(Δ)  (Δ'nın kendi sahte EDM'sinin yarısı).
Test: yalnız kayma desenini statik hata olarak koy (kuadrupol 3 μm: q = Δq, saptırıcı = 0; saptırıcı 1e-5:
q = 0, saptırıcı = Δ), normal polaritede D₊(Δ)'yı ölç, teshis_genlik_tarama'daki −2(B − taban) ile desen
desen karşılaştır.
Neden önemli: B = −½D₊(Δ) ise, B'nin işareti desene göre rastgeledir (statik sahte EDM'nin desenler üzerinden
ortalaması sıfır: x ve y ya da ε ve φ bileşenleri bağımsız). O zaman B de, kayma her çiftte farklı bir rastgele
desense, deney ortalamasında söner; yalnız AYNI kayma her çiftte tekrarlanırsa yanlılık olur.
σ_d = 1e-5 desenleri (seed 0–5), kusurlu_polarite.states ile aynı rastgele çekimler.
Çıktı: sonuclar/teshis_kayma_kendisi.jsonl.  Kullanım: python3 tests/teshis_kayma_kendisi.py [işçi] ; ... ozet
"""
import os, sys, json
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_kayma_kendisi.jsonl")
GT = os.path.join(REV, "sonuclar", "teshis_genlik_tarama.jsonl")
KP = os.path.join(REV, "sonuclar", "kusurlu_polarite.jsonl")
SD = 1e-5
SEEDS = range(6)
CASES = (("q", 3e-6), ("d", 1e-5))
# Ek: saptırıcı kaymasında yalnız φ (roll) bileşeninin işareti çevrilir. D₊ saf ε×φ çapraz terimiyse
# D₊(Δε, −Δφ) = −D₊(Δε, Δφ) → bağımsız ε, φ kaymalarında B'nin desenler üzerinden ortalaması tam sıfır.
EK = (("d_phi", 1e-5),)


def state(t):
    import kusurlu_polarite as K
    S = K.states(t["seed"], SD)
    q0x, q0y, ex, ey = S["S0"]
    z = np.zeros_like(q0x)
    if t["kind"] == "q":
        k = t["amp"] / 0.3e-6
        qx, qy, _, _ = S["dq_yok"]
        return k * (qx - q0x), k * (qy - q0y), z, z
    k = t["amp"] / 1e-7
    _, _, ex2, ey2 = S["dd_yok"]
    sy = -1.0 if t["kind"] == "d_phi" else 1.0
    return z, z, k * (ex2 - ex), sy * k * (ey2 - ey)


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy, ex, ey = state(t)
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), 1.0)
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks():
    return [dict(kind=k, amp=a, seed=s, direction=d) for k, a in CASES + EK for s in SEEDS for d in (-1, 1)]


def key(t):
    return (t["kind"], t["amp"], t["seed"], t["direction"])


def ozet():
    D = lambda v: (v[1] - v[-1]) / 2
    base = {}
    for r in map(json.loads, open(KP)):
        base.setdefault((r["sig_d"], r["seed"], r["state"], r["gs"]), {})[r["direction"]] = r["f_target"]
    g = {}
    for r in map(json.loads, open(GT)):
        if r["kind"] in ("q", "d"):
            g.setdefault((r["kind"], r["amp"], r["sign"], r["seed"]), {})[r["direction"]] = r["f_target"]
    me = {}
    for r in map(json.loads, open(OUT)):
        me.setdefault((r["kind"], r["amp"], r["seed"]), {})[r["direction"]] = r["f_target"]
    print("Hedef biriminde. D₊(Δ): yalnız kayma deseni statik hata olarak, normal polarite.")
    print("Hipotez: B − taban = −½ D₊(Δ)  ⇔  D₊(Δ) = −2(B − taban).\n")
    for kind, a in CASES:
        lab = "kuadrupol 3 μm" if kind == "q" else "saptırıcı 1e-5"
        print(lab)
        X, Y = [], []
        for s in SEEDS:
            p = base.get((SD, s, "S0", 1.0)); fl = base.get((SD, s, "S0", -1.0))
            pl = g.get((kind, a, 1, s)); mi = g.get((kind, a, -1, s)); m = me.get((kind, a, s))
            if not all(v and len(v) == 2 for v in (p, fl, pl, mi, m)):
                continue
            Dp = (D(p) + D(pl)) / 2; Dm = (D(p) + D(mi)) / 2; Df = (D(p) + D(fl)) / 2
            pred = -2 * ((Dp + Dm) / 2 - Df)
            X.append(pred); Y.append(D(m))
            print(f"   desen {s}:  −2(B − taban) = {pred:9.3g}    D₊(Δ) ölçülen = {D(m):9.3g}")
        if X:
            X, Y = np.array(X), np.array(Y)
            print(f"   oran ölçülen/öngörülen: medyan {np.median(Y / X):.3g};  korelasyon {np.corrcoef(X, Y)[0, 1]:.3f}\n")
    P = [(s, D(me[("d", 1e-5, s)]), D(me[("d_phi", 1e-5, s)])) for s in SEEDS
         if len(me.get(("d", 1e-5, s), {})) == 2 and len(me.get(("d_phi", 1e-5, s), {})) == 2]
    if P:
        print("saptırıcı 1e-5, yalnız φ çevrilince (saf ε×φ ise D(ε,−φ) = −D(ε,φ)):")
        for s, a, b in P:
            print(f"   desen {s}:  D(ε, φ) = {a:9.4g}    D(ε, −φ) = {b:9.4g}    toplam/fark = {(a + b) / (a - b):+.2e}")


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
