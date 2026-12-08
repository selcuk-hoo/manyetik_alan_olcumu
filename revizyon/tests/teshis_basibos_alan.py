#!/usr/bin/env python3
"""teshis_basibos_alan.py — Başıboş (polariteyle dönmeyen) manyetik alan polarite çevirmede ne bırakır?

Fikir (literatur/tarama_polarite_merkez_kaymasi.md, literatur/ref_lee_prab2026.md): kuadrupolün içinde akımdan
bağımsız bir B_s alanı, toplam alanı g(x − dx) + B_s yapar → etkin merkez dx − B_s/g. g polariteyle işaret
değiştirdiği için iki polarite arasında merkez 2B_s/g kayar: POLARİTEYE BAĞLI kayma (söndürülemeyen tür).
Lee ve diğ. (PRAB 29, 094701) B_x'i halka boyu elektrik kuadrupol/sekstupol alanıyla inceler ve tam
söndürme bulur; saptırıcı başına alan (ε) ve roll (φ) hatalarıyla çarpımı kapsamaz. Bizim antitetik
sonuç: polariteye bağlı merkez kaymasının kalan sahte EDM'si σ_d ile doğrusal, σ_d = 0'da tabanda.

Testler (σ_d = 1e-5 seed 0–11, σ_d = 0 seed 0–2; durumlar sonuclar/basibos_durumlar.json'dan — Linux'ta
kusurlu_polarite.states S0 ile birebir aynı üretilir, Mac'te matris gerekmez):
  taban : S0, iki polarite, CW/CCW (alan yok)
  A     : kuadrupol içinde rastgele B_s (kuadrupol başına bağımsız, iki düzlem, 1 nT rms, ±):
          "+" koşusu S0 (BBA alanla yapılmış), "−" koşusunda merkez q0 + 2B_s/G₊ (G₊ işaretli gradyan)
  C     : düzelticilerin polariteyle eksik dönmesi, κ = ±1e-4: "−" koşusunda q0 + κ·c (c: düzeltici)
  B     : halka boyu radyal alan B_r = ±1 nT·cos(Nθ), N = 0, 2 (integrator_rev B0rad_harm), iki polaritede
          de aynı alan, BBA yeniden yapılmaz (Lee ve diğ. ile aynı kurulum); σ_d = 0 (seed 0–2), 1e-5 (0–5)
  yorunge: B_r = ±1 nT, N = 0, 2 için ideal örgüde kapalı yörünge genliği (Lee ve diğ. Tablo III ile karşılaştırma:
          N = 0 → 1.45 μm; N = 2 → 6.84 CW / 7.07 CCW μm)
          Doğrulama (Linux, 2026-12-08, ideal örgü, +1 nT, CW, + polarite): N = 0 → 1.546 μm, N = 1 → 1.888,
          N = 2 → 6.068, N = 3 → 2.046 μm; N ≠ 0'da ortalama y ≈ 0 (beklendiği gibi). N = 2 farkı (%11) dikey
          ayar farkıyla tutarlı: düz-yaklaşım oranı ν²/(ν²−4) bizde 3.93 → ν_y ≈ 2.32, Lee'de ν_y = 2.245.
          DİKKAT: bu doğrulama integrator_rev.cpp'deki N ≠ 0 hatası düzeltildikten SONRA geçerli (yaylarda
          açı yerel çerçevede ölçülüyordu; eski motor N = 2'de 2.67 μm ve sahte bir N = 0 bileşeni veriyordu).
          N = 0 yolu değişmedi.
Çıktı: sonuclar/teshis_basibos_alan.jsonl, sonuclar/basibos_yorunge.jsonl
Kullanım: python3 tests/teshis_basibos_alan.py durumlar   (yalnız Linux'ta, bir kez; json git'te)
          python3 tests/teshis_basibos_alan.py yorunge [-w İŞÇİ]
          python3 tests/teshis_basibos_alan.py [-w İŞÇİ] [--sadece taban,A,C,B]
          python3 tests/teshis_basibos_alan.py ozet
"""
import os, sys, json, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T); BASE = os.path.dirname(REV)
sys.path[:0] = [REV, T]
OUT = os.path.join(REV, "sonuclar", "teshis_basibos_alan.jsonl")
OUT_Y = os.path.join(REV, "sonuclar", "basibos_yorunge.jsonl")
DUR = os.path.join(REV, "sonuclar", "basibos_durumlar.json")
NQ = 48
KAPSAM = {0.0: range(3), 1e-5: range(12)}
KAPSAM_B = {0.0: range(3), 1e-5: range(6)}
B_A = 1e-9          # A: kuadrupol içi rastgele alan rms [T]
KAPPA = 1e-4        # C: düzeltici dönüş kusuru
B_B = 1e-9          # B: halka boyu radyal alan genliği [T]
N_B = (0, 2)
G = float(json.load(open(os.path.join(BASE, "params.json")))["g1"])
S_Q = np.where(np.arange(NQ) % 2 == 0, 1.0, -1.0)     # QF0, QD0, QF1, QD1, ... → G₊ işareti


def durumlar():
    """σ_d, seed → e, c, q0 (kusurlu_polarite.states S0 ile aynı çekimler) + birim alan deseni b."""
    import teshis_statik_saptirici as TS
    import kusurlu_polarite as K
    out = {}
    for sd, ss in KAPSAM.items():
        for s in ss:
            if sd > 0:
                e, c = TS.state(s, sd)
            else:
                e = {pl: np.zeros(NQ) for pl in "xy"}; c = {pl: np.zeros(NQ) for pl in "xy"}
            rng = np.random.default_rng(110_000 + s)
            q0 = {pl: c[pl] + rng.normal(0, K.SIG_Q0, NQ) for pl in ("x", "y")}
            S = K.states(s, sd)["S0"]
            assert np.allclose(S[0], q0["x"]) and np.allclose(S[1], q0["y"]) and np.allclose(S[2], e["x"])
            rb = np.random.default_rng(130_000 + s)
            b = {pl: rb.normal(0, 1.0, NQ) for pl in ("x", "y")}
            out[f"{sd:g}_{s}"] = {f"{k}{pl}": v[pl].tolist() for k, v in (("e", e), ("c", c), ("q0", q0), ("b", b))
                                  for pl in "xy"}
    json.dump(out, open(DUR, "w"))
    print("yazıldı:", DUR, len(out), "durum")


def _st(sd, s):
    d = json.load(open(DUR))[f"{sd:g}_{s}"]
    return {k: np.asarray(v) for k, v in d.items()}


def _alan(amp, N):
    """false_edm_mode_scan.setup_fields'i halka boyu radyal alanla sarar (amp = 0 → alan yok)."""
    import sahte_edm_donmus  # noqa: F401  (sys.path ve integrator takma adı)
    import false_edm_mode_scan as FM
    orig = getattr(FM, "_orig_setup_fields", FM.setup_fields)
    FM._orig_setup_fields = orig

    def sf(cfg):
        out = orig(cfg)
        out[0].B0rad_harm_amp = float(amp); out[0].B0rad_harm_N = float(N)
        return out
    FM.setup_fields = sf


def state(t):
    S = _st(t["sd"], t["seed"])
    qx, qy, ex, ey = S["q0x"], S["q0y"], S["ex"], S["ey"]
    if t["test"] == "A":
        k = 2 * t["sign"] * B_A / G
        qx = qx + k * S["bx"] / S_Q; qy = qy + k * S["by"] / S_Q
    elif t["test"] == "C":
        qx = qx + t["sign"] * KAPPA * S["cx"]; qy = qy + t["sign"] * KAPPA * S["cy"]
    return qx, qy, ex, ey


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    _alan(t["sign"] * B_B if t["test"] == "B" else 0.0, t.get("N", 0))
    qx, qy, ex, ey = state(t)
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), t["gs"])
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks(sadece=("taban", "A", "C", "B")):
    L = []
    if "taban" in sadece:
        L += [dict(test="taban", sd=sd, seed=s, sign=0, gs=g, direction=d)
              for sd, ss in KAPSAM.items() for s in ss for g in (1.0, -1.0) for d in (-1, 1)]
    if "A" in sadece:
        L += [dict(test="A", sd=sd, seed=s, sign=sg, gs=-1.0, direction=d)
              for sd, ss in KAPSAM.items() for s in ss for sg in (1, -1) for d in (-1, 1)]
    if "C" in sadece:
        L += [dict(test="C", sd=1e-5, seed=s, sign=sg, gs=-1.0, direction=d)
              for s in KAPSAM[1e-5] for sg in (1, -1) for d in (-1, 1)]
    if "B" in sadece:
        L += [dict(test="B", N=N, sd=sd, seed=s, sign=sg, gs=g, direction=d)
              for N in N_B for sd, ss in KAPSAM_B.items() for s in ss for sg in (1, -1)
              for g in (1.0, -1.0) for d in (-1, 1)]
    return L


def key(t):
    return json.dumps({a: t[a] for a in sorted(t) if a not in ("f_target", "w1")})


def yorunge_task(t):
    """İdeal örgü (hata yok, dG = 0), B_r = amp·cos(Nθ): bir tur boyunca düşey kapalı yörünge."""
    _alan(t["amp"], t["N"])
    import sahte_edm_donmus as SD
    import integrator_rev, false_edm_4d
    import false_edm_mode_scan as FM
    ms = SD.launcher(0.0)
    false_edm_4d._make_state = ms; FM._make_state = ms
    from false_edm_4d import find_co_4d, _T_rev
    cfg = json.load(open(os.path.join(BASE, "params.json"))); cfg["direction"] = float(t["direction"])
    for k in ("g0", "g1", "g2"):
        cfg[k] = float(cfg[k]) * t["gs"]
    fields, y0, beta0, R0_, p_mag, d = FM.setup_fields(cfg)
    z = np.zeros(NQ)
    Tr = _T_rev(fields, beta0, R0_)
    v_co, _ = find_co_4d(fields, p_mag, d, z, z, z, Tr, n_turns=14, n_iter=2, dG=z)
    launch = ms(v_co, p_mag, d, [0.0, 0.0, d])
    hist, _, _ = integrator_rev.integrate_particle(launch, 0.0, Tr, float(cfg["dt"]), fields=fields,
                                                   return_steps=3000, quad_dx=z, quad_dy=z, quad_tilt=z, quad_dG=z)
    y = np.asarray(hist[:, 1], float)
    return dict(t, y_max_um=float(np.max(np.abs(y)) * 1e6), y_mean_um=float(np.mean(y) * 1e6),
                y=(y[::30] * 1e6).round(4).tolist())


def yorunge(W):
    TS_ = [dict(N=N, amp=a, direction=d, gs=g) for N in N_B for a in (B_B, -B_B, 0.0)
           for d in (1, -1) for g in (1.0, -1.0)]
    done = {json.dumps({k: r[k] for k in ("N", "amp", "direction", "gs")}) for r in map(json.loads, open(OUT_Y))} \
        if os.path.exists(OUT_Y) else set()
    TS_ = [t for t in TS_ if json.dumps({k: t[k] for k in ("N", "amp", "direction", "gs")}) not in done]
    with ProcessPoolExecutor(W) as pool:
        for r in pool.map(yorunge_task, TS_):
            open(OUT_Y, "a").write(json.dumps(r) + "\n")
            print({k: r[k] for k in r if k != "y"}, flush=True)


def ozet():
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")
    if os.path.exists(OUT_Y):
        Y = [json.loads(l) for l in open(OUT_Y)]
        print("Yörünge doğrulaması (ideal örgü, B_r = 1 nT·cos Nθ): ½[y(+1 nT) − y(−1 nT)] en büyük |.| [μm]")
        print("  Lee ve diğ. Tablo III: N=0 → 1.45 (CW ve CCW); N=2 → 6.84 CW / 7.07 CCW (pozitif polarite)")
        for N in N_B:
            for g in (1.0, -1.0):
                for d in (1, -1):
                    r = {round(x["amp"] * 1e9): x for x in Y if x["N"] == N and x["gs"] == g and x["direction"] == d}
                    if 1 in r and -1 in r:
                        dy = (np.array(r[1]["y"]) - np.array(r[-1]["y"])) / 2
                        y0 = r.get(0, {}).get("y_max_um", float("nan"))
                        print(f"  N={N} polarite {'+' if g > 0 else '−'} yön {d:+d}: {np.max(np.abs(dy)):.3f} μm"
                              f"   (alan yokken artık {y0:.3f})")
        print()
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    g = {}
    for r in rows:
        g.setdefault((r["test"], r.get("N"), r["sd"], r["seed"], r["sign"], r["gs"]), {})[r["direction"]] = r["f_target"]
    D = lambda v: (v[1] - v[-1]) / 2 if v and len(v) == 2 else None
    print("Hedef biriminde (1 = 1e-29 e·cm). D̄ = ½(D₊ + D₋); taban = alan/kusur yokken D̄.")
    print("Tek kısım O = ½[D̄(+) − D̄(−)] (alanla/κ ile doğrusal), çift kısım B = ½[D̄(+) + D̄(−)] − taban.")
    print("Polariteye bağlı oldukları için İKİSİ DE deneyde YANLILIKTIR (ortalamayla gitmez).\n")
    for test, lab in (("A", "A: kuadrupol içi rastgele alan 1 nT rms"), ("C", f"C: düzeltici dönüş kusuru κ = {KAPPA:g}")):
        for sd in KAPSAM:
            O, Bv = [], []
            for s in KAPSAM[sd]:
                p = D(g.get(("taban", None, sd, s, 0, 1.0))); fl = D(g.get(("taban", None, sd, s, 0, -1.0)))
                a = D(g.get((test, None, sd, s, 1, -1.0))); b = D(g.get((test, None, sd, s, -1, -1.0)))
                if None in (p, fl, a, b):
                    continue
                Dp, Dm, Df = (p + a) / 2, (p + b) / 2, (p + fl) / 2
                O.append((Dp - Dm) / 2); Bv.append((Dp + Dm) / 2 - Df)
            if O:
                print(f"{lab}, σ_d = {sd:g}: n={len(O)}  rms O = {rms(O):.3g}   rms B = {rms(Bv):.3g}   "
                      f"O değerleri {np.round(O, 2)}")
    print()
    for N in N_B:
        for sd in KAPSAM_B:
            O, Bv, F = [], [], []
            for s in KAPSAM_B[sd]:
                p = D(g.get(("taban", None, sd, s, 0, 1.0))); fl = D(g.get(("taban", None, sd, s, 0, -1.0)))
                v = {(sg, gs): D(g.get(("B", N, sd, s, sg, gs))) for sg in (1, -1) for gs in (1.0, -1.0)}
                if None in (p, fl) or None in v.values():
                    continue
                Df = (p + fl) / 2
                Dp = (v[(1, 1.0)] + v[(1, -1.0)]) / 2; Dm = (v[(-1, 1.0)] + v[(-1, -1.0)]) / 2
                O.append((Dp - Dm) / 2); Bv.append((Dp + Dm) / 2 - Df); F.append(Df)
            if O:
                print(f"B: halka boyu B_r = 1 nT, N = {N}, σ_d = {sd:g}: n={len(O)}  rms O = {rms(O):.3g}   "
                      f"rms B = {rms(Bv):.3g}   (taban rms {rms(F):.3g})  O değerleri {np.round(O, 2)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="kos")
    ap.add_argument("-w", type=int, default=4)
    ap.add_argument("--sadece", default="taban,A,C,B")
    a = ap.parse_args()
    if a.komut == "durumlar":
        durumlar(); sys.exit()
    if a.komut == "ozet":
        ozet(); sys.exit()
    if a.komut == "yorunge":
        yorunge(a.w); ozet(); sys.exit()
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS_ = [t for t in tasks(tuple(a.sadece.split(","))) if key(t) not in done]
    print(len(TS_), "görev", flush=True)
    with ProcessPoolExecutor(a.w) as pool:
        for r in pool.map(task, TS_):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
