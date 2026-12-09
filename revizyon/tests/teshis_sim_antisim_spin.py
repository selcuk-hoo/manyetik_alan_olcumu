#!/usr/bin/env python3
"""teshis_sim_antisim_spin.py — v1'in merkez iddiası spin düzeyinde: simetrik bileşen "yörüngede zayıf, spinde güçlü" mü?

v1 (arXiv, §III): "simetrik bileşen yörüngeye silik görünür, ama aynı alanın spine etkisi geometrik faz yüzünden
küçük değildir" — yörünge/spin dengesizliği. Yörünge düzeyinde simetrik kazanç antisimetriğin 0.21–0.24'ü
(tek demet; tests/teshis_yon_paritesi.py ve 2026-12-09 kontrolleri). Sahte EDM x ve y yörüngelerinin çarpımıysa
simetrik desenin spin ağırlığı yaklaşık bu oranın karesi (~1/20) olmalı → dengesizlik YOK. Bu test ölçer.
Kurulum (v1'e yakın): σ_d = 0 (saptırıcı hatası yok), polarite +, tek polarite EDM kanalı D = ½(f_CW − f_CCW),
nrad/s (1 nrad/s ≙ 1e-29 e·cm). Kuadrupol kaçıklığı 10 μm rms (her düzlem, bağımsız rastgele), desen 0–11 (2026-12-09: 0–3'ten 12'ye çıkarıldı),
"gerçek makine" (dG deseni 0.002).
  1) Ham desen ve parçaları (bilineer: D(tam) = D(ss) + D(sa) + D(as) + D(aa); ilk harf x, ikinci y düzlemi):
     tam, ss (iki düzlem simetrik), aa, sa, as.
  2) Yörünge düzeltmesinden sonra kalan (BPM yere sabit, ρ = 0; BPM gürültüsü 1 μm; ofset bilinir; TSVD 1e-4;
     kuadrupol içi düzelticiler ≡ merkez kayması; gerçek okuma %0.2 gradyan hatalı matrisle):
     r1_tam (tek demet, CCW), r1_ss, r1_aa (tek demet artığının simetrik / antisimetrik parçası), r2_tam (iki demet).
Ayrıca her desende yörünge düzeyi: CCW yörüngesi rms (x·y çarpımı) → spin oranı ile karşılaştırma.
Kullanım: python3 tests/teshis_sim_antisim_spin.py [-w 4] ; ... ozet
Çıktı: sonuclar/teshis_sim_antisim_spin.jsonl
"""
import os, sys, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_sim_antisim_spin.jsonl")
NQ = 48
SIG = 10e-6
SIG_N = 1e-6
SEEDS = range(12)
# sıra = koşu önceliği (ana iddiayı taşıyanlar önce): oran (ss, aa), düzeltme (r1, r2), sonra karışık parçalar
VARS = ("ss", "aa", "r1_tam", "r2_tam", "r1_ss", "r1_aa", "sa", "as", "tam")

Ps = np.zeros((NQ, NQ)); Pa = np.zeros((NQ, NQ))
for _k in range(24):
    _v = np.zeros(NQ); _v[2 * _k] = _v[2 * _k + 1] = 1 / np.sqrt(2); Ps += np.outer(_v, _v)
    _w = np.zeros(NQ); _w[2 * _k] = 1 / np.sqrt(2); _w[2 * _k + 1] = -1 / np.sqrt(2); Pa += np.outer(_w, _w)


def state(seed, var):
    """(qx, qy) [m] — kuadrupol etkin merkezleri (düzeltme sonrası için artık)."""
    import adim2_deflector as A2
    from build_rtrue import path as rtp
    cwd = os.getcwd(); os.chdir(REV)
    try:
        rng = np.random.default_rng(140_000 + seed)
        q = {pl: rng.normal(0, SIG, NQ) for pl in ("x", "y")}
        P = {"s": Ps, "a": Pa}
        if var in ("tam",):
            return q["x"], q["y"]
        if var in ("ss", "aa", "sa", "as"):
            return P[var[0]] @ q["x"], P[var[1]] @ q["y"]
        M = A2.load_mats(); res = {}
        for pl in ("x", "y"):
            Tq = {b: np.load(rtp("d" + pl, b, 0.002)) for b in ("ccw", "cw")}
            yc = Tq["ccw"] @ q[pl] + rng.normal(0, SIG_N, NQ)
            yw = Tq["cw"] @ q[pl] + rng.normal(0, SIG_N, NQ)
            if var.startswith("r1"):
                est = A2.tsvd_solve(M[pl]["R_ccw"], yc, 1e-4)
            else:
                est = A2.tsvd_solve(np.vstack([M[pl]["R_ccw"], M[pl]["R_cw"]]), np.r_[yc, yw], 1e-4)
            res[pl] = q[pl] - est
        if var.endswith("_ss"):
            return Ps @ res["x"], Ps @ res["y"]
        if var.endswith("_aa"):
            return Pa @ res["x"], Pa @ res["y"]
        return res["x"], res["y"]
    finally:
        os.chdir(cwd)


def orbit_info(seed, var):
    import adim2_deflector as A2
    cwd = os.getcwd(); os.chdir(REV)
    try:
        M = A2.load_mats(); qx, qy = state(seed, var)
        rx = float(np.sqrt(np.mean((M["x"]["R_ccw"] @ qx) ** 2))); ry = float(np.sqrt(np.mean((M["y"]["R_ccw"] @ qy) ** 2)))
        return dict(qx_um=float(np.sqrt(np.mean(qx ** 2)) * 1e6), qy_um=float(np.sqrt(np.mean(qy ** 2)) * 1e6),
                    orbx_um=rx * 1e6, orby_um=ry * 1e6)
    finally:
        os.chdir(cwd)


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy = state(t["seed"], t["var"])
    z = np.zeros(NQ)
    integrator_rev.DEFL_DE = z; integrator_rev.DEFL_ROLL = z
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), 1.0)
    return dict(t, f=f, f_target=f / 1e-9, w1=w1)


def tasks():
    return [dict(seed=s, var=v, direction=d) for v in VARS for s in SEEDS for d in (-1, 1)]


def key(t):
    return (t["seed"], t["var"], t["direction"])


def ozet():
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    f = {}
    for r in rows:
        f.setdefault((r["seed"], r["var"]), {})[r["direction"]] = r["f_target"]
    D = {k: (v[1] - v[-1]) / 2 for k, v in f.items() if len(v) == 2}
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if len(a) else float("nan")
    print("D = ½(f_CW − f_CCW), nrad/s; σ_d = 0, polarite +, kaçıklık 10 μm rms; yörünge: CCW, rms μm (x / y)")
    for v in VARS:
        Ds = [D[(s, v)] for s in SEEDS if (s, v) in D]
        if not Ds:
            continue
        oi = [orbit_info(s, v) for s in SEEDS if (s, v) in D]
        print(f"  {v:7s} n={len(Ds)}  D = {[round(x, 2) for x in Ds]}  rms {rms(Ds):.3g}   kaçıklık "
              f"{np.mean([o['qx_um'] for o in oi]):.2f}/{np.mean([o['qy_um'] for o in oi]):.2f}  yörünge "
              f"{np.mean([o['orbx_um'] for o in oi]):.1f}/{np.mean([o['orby_um'] for o in oi]):.1f}")
    ok = [s for s in SEEDS if all((s, v) in D for v in ("tam", "ss", "aa", "sa", "as"))]
    if ok:
        print("Bilineerlik: D(tam) − [D(ss)+D(sa)+D(as)+D(aa)] =",
              [round(D[(s, 'tam')] - sum(D[(s, v)] for v in ('ss', 'sa', 'as', 'aa')), 3) for s in ok])
        rs = rms([D[(s, "ss")] for s in ok]); ra = rms([D[(s, "aa")] for s in ok])
        o_s = [orbit_info(s, "ss") for s in ok]; o_a = [orbit_info(s, "aa") for s in ok]
        orb = (np.mean([o["orbx_um"] * o["orby_um"] for o in o_s]) / np.mean([o["orbx_um"] * o["orby_um"] for o in o_a]))
        print(f"Spin oranı D(ss)/D(aa) rms = {rs / ra:.4f}   yörünge çarpımı oranı (x·y) ss/aa = {orb:.4f}"
              f"   → dengesizlik (spin/yörünge) = {rs / ra / orb:.2f}  (≫1: simetrik spinde güçlü = v1)")
        rng = np.random.default_rng(1); bs = []
        ss_ = np.array([D[(s, "ss")] for s in ok]); aa_ = np.array([D[(s, "aa")] for s in ok])
        for _ in range(2000):
            i = rng.integers(0, len(ok), len(ok))
            bs.append(rms(ss_[i]) / max(rms(aa_[i]), 1e-12) / orb)
        print(f"  dengesizlik, desenler üzerinden bootstrap %16–84: {np.percentile(bs, 16):.2f}–{np.percentile(bs, 84):.2f}"
              f"  (n = {len(ok)})")
    for v in ("r1_tam", "r2_tam", "r1_ss", "r1_aa"):
        Ds = np.abs([D[(s, v)] for s in SEEDS if (s, v) in D])
        if len(Ds):
            print(f"  {v:7s} |D| medyan {np.median(Ds):.3g}  maks {np.max(Ds):.3g}  hedef-üstü {int(np.sum(Ds > 1))}/{len(Ds)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="kos")
    ap.add_argument("-w", type=int, default=4)
    a = ap.parse_args()
    if a.komut == "ozet":
        ozet(); sys.exit()
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS = [t for t in tasks() if key(t) not in done]
    print(len(TS), "görev", flush=True)
    with ProcessPoolExecutor(a.w) as pool:
        for r in pool.map(task, TS):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r["seed"], r["var"], r["direction"], f"f={r['f_target']:.4g}", flush=True)
    ozet()
