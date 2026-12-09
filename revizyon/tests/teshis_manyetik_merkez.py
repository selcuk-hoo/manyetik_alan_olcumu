#!/usr/bin/env python3
"""teshis_manyetik_merkez.py — İki demet izleyici, kuadrupolün MANYETİK merkezinin polariteye bağlı kaymasını düzeltebilir mi?

Bağlam (HIKAYE §6 madde 9–10): polariteye bağlı kuadrupol kayması (− koşusunda makine hep farklı) polarite
çevirmeyle sönmez; σ_d = 1e-5'te D̄ = 1 nrad/s için ≲ 6 nm rms. İki demet izleyici bunu ~190 kat genişletir, ama
yalnız MEKANİK kayma için sınandı: orada BPM kuadrupole rijit bağlı (ρ = 1) ve kuadrupolle birlikte kayar,
okuma Δr = (R − I)Δq. Kuadrupol içindeki, akımla dönmeyen bir alan B_s (başıboş alan, dipol düzeltme bobininin
eksik dönüşü) ise MANYETİK merkezi 2B_s/g kaydırır (1 nT ≙ 9.5 nm; madde 10 A testi): kuadrupol ve BPM yerinde
kalır, okuma Δr = R·Δm. Akımdan gelen kuvvet ve ısınma ∝ I² → mekanik kayma polariteye bağlı olamaz; polariteye
bağlı kaymanın gerçekçi kaynağı manyetiktir.

Yöntem: − koşusunda etkin merkez q0 + Δm (Δm = kusurlu_polarite'deki Δq deseni, rms 0.3 μm; "düzeltme yok" durumu
spin için kusurlu_polarite dq_yok ile özdeş). İzleyici − koşusunda iki demetin yörüngesini + koşusunun ters
demetiyle karşılaştırır (ideal çevirmede CW(−) ≡ CCW(+): BPM ofsetleri aynı BPM'de söner) → Δr = R_gerçek·Δm
(+ gürültü). Kestirim Δm̂ ile − koşusunda kuadrupol içi düzelticiler (≡ merkez kayması) ayarlanır: q0 + Δm − Δm̂.
  dm_r1     : izleyici standart modeli (ρ = 1, R − I) kullanır, gürültüsüz  → model yanlış
  dm_r0_tek : izleyici doğru modeli (ρ = 0, R) kullanır; tek çift: δ = 0.05 μm (BPM–kuadrupol) + 14 nm gürültü
              (kusurlu_polarite dq_E4 ile aynı düzey)
  dm_r0_ort : doğru model, çok sayıda çiftin ortalaması (kayma polariteye bağlı → sabit; ortalanabilir): 1 nm
TSVD 1e-4, nominal model matrisleri, gerçek okuma %0.2 gradyan hatalı matrisle (kusurlu_polarite ile aynı).
D̄ = ½[D₊(S0) + D₋(durum)], f hedef biriminde (1 nrad/s ≙ 1e-29 e·cm). D₊(S0), dq_yok, dq_E4:
sonuclar/kusurlu_polarite.jsonl'dan (aynı desen ve σ_d).
σ_d = 1e-5, desen 0–5.  Kullanım: python3 tests/teshis_manyetik_merkez.py [-w 4] ; ... ozet
Çıktı: sonuclar/teshis_manyetik_merkez.jsonl
"""
import os, sys, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_manyetik_merkez.jsonl")
KP = os.path.join(REV, "sonuclar", "kusurlu_polarite.jsonl")
NQ = 48
SD = 1e-5
SEEDS = range(6)
KINDS = ("dm_r1", "dm_r0_tek", "dm_r0_ort")
RCOND = 1e-4


def state(seed, kind, tani=False):
    import kusurlu_polarite as K
    import adim2_deflector as A2
    from build_rtrue import path as rtp
    cwd = os.getcwd(); os.chdir(REV)
    try:
        S = K.states(seed, SD)
        M = A2.load_mats(); I = np.eye(NQ)
        rng = np.random.default_rng(130_000 + seed)
        out, info = {}, {}
        for i, pl in enumerate(("x", "y")):
            q0 = S["S0"][i]; dm = S["dq_yok"][i] - q0
            Tq = {b: np.load(rtp("d" + pl, b, 0.002)) for b in ("ccw", "cw")}
            if kind == "dm_r0_tek":
                y = [Tq[b] @ dm - rng.normal(0, K.DELTA_BPM, NQ) + rng.normal(0, K.SIG_N, NQ) for b in ("ccw", "cw")]
            elif kind == "dm_r0_ort":
                y = [Tq[b] @ dm + rng.normal(0, 1e-9, NQ) for b in ("ccw", "cw")]
            else:
                y = [Tq[b] @ dm for b in ("ccw", "cw")]
            off = I if kind == "dm_r1" else 0.0
            A = np.vstack([M[pl]["R_ccw"] - off, M[pl]["R_cw"] - off])
            est = A2.tsvd_solve(A, np.r_[y[0], y[1]], RCOND)
            out[pl] = q0 + dm - est
            info[pl] = dict(kayma_um=float(np.sqrt(np.mean(dm ** 2)) * 1e6),
                            kalan_um=float(np.sqrt(np.mean((dm - est) ** 2)) * 1e6))
        res = (out["x"], out["y"], S["S0"][2], S["S0"][3])
        return (res, info) if tani else res
    finally:
        os.chdir(cwd)


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy, ex, ey = state(t["seed"], t["state"])
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), -1.0)
    return dict(t, f=f, f_target=f / 1e-9, w1=w1)


def tasks():
    return [dict(sig_d=SD, seed=s, state=k, gs=-1.0, direction=d) for k in KINDS for s in SEEDS for d in (-1, 1)]


def key(t):
    return (t["sig_d"], t["seed"], t["state"], t["gs"], t["direction"])


def ozet():
    rows = [json.loads(l) for l in open(KP)]
    if os.path.exists(OUT):
        rows += [json.loads(l) for l in open(OUT)]
    f = {}
    for r in rows:
        if r["sig_d"] == SD:
            f.setdefault((r["seed"], r["state"], r["gs"]), {})[r["direction"]] = r["f_target"]
    Dk = {k: (v[1] - v[-1]) / 2 for k, v in f.items() if len(v) == 2}
    print("D̄ = ½[D₊(S0) + D₋(durum)], nrad/s (1 nrad/s ≙ 1e-29 e·cm); σ_d = 1e-5; − koşusunda kuadrupol merkezi")
    print("polariteye bağlı kaymış (rms ~0.28 μm, iki düzlem). Kalan merkez hatası: yörünge düzeyi, desen ortalaması.")
    cases = [("S0", "kusursuz çevirme (taban)", None), ("dq_yok", "kayma, izleyici yok (mekanik = manyetik)", None),
             ("dq_E4", "MEKANİK kayma, iki demet izleyici (ρ = 1)", None),
             ("dm_r1", "MANYETİK kayma, izleyici ρ = 1 modeliyle", "dm_r1"),
             ("dm_r0_tek", "MANYETİK, doğru model (ρ = 0), tek çift", "dm_r0_tek"),
             ("dm_r0_ort", "MANYETİK, doğru model, çok çift ortalaması", "dm_r0_ort")]
    for st, lab, kind in cases:
        E = [(Dk[(s, "S0", 1.0)] + Dk[(s, st, -1.0)]) / 2 for s in SEEDS
             if (s, "S0", 1.0) in Dk and (s, st, -1.0) in Dk]
        if not E:
            continue
        extra = ""
        if kind:
            inf = [state(s, kind, tani=True)[1] for s in SEEDS]
            extra = "  kalan merkez x/y {:.3f}/{:.3f} μm".format(np.mean([i["x"]["kalan_um"] for i in inf]),
                                                                 np.mean([i["y"]["kalan_um"] for i in inf]))
        print(f"  {lab:44s} n={len(E)}  |D̄| medyan {np.median(np.abs(E)):.3g}  rms {np.sqrt(np.mean(np.square(E))):.3g}"
              f"  maks {np.max(np.abs(E)):.3g}{extra}")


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
            print(r["seed"], r["state"], r["direction"], f"f={r['f_target']:.4g}", flush=True)
    ozet()
