#!/usr/bin/env python3
"""teshis_basibos_duzeltme.py — Başıboş radyal alanın yörüngesi deneydeki gibi düzeltilince sahte EDM'den ne kalır?

⚠ UYARI (2026-12-09): Bu betiğin varsayılan motoru (lib_integrator_rev.so) DEFL_BR'yi saptırıcı boyunca SABİT GLOBAL X
yönünde uygular → yay boyunca ~%6.5 boyuna (B_s) sızıntı. Bu, D1/D1b/D2 (saptırıcı radyal-B düzeltici) spin sonuçlarında
yörüngeden bağımsız ~19'luk YAPAY bir O artığı yarattı (D1b desen 0: −26.4 → yerel radyal düzelticiyle −0.02).
Bu dosyadaki D1/D1b/D2 satırları ARTEFAKTTIR; doğru olanlar tests/teshis_basibos_cerceve.py (radyal motor) çıktısıdır.
D3 ve D4 DEFL_BR kullanmaz → motor seçiminden bağımsız, geçerli. Ayarlar (basibos_duzeltme.json) geçerli kalır:
radyal motorda D2 kalan BPM yörüngesi 0.013 → 0.017 μm, D1b değişmez.

Önceki sonuç (teshis_basibos_alan.py B testi + teshis_basibos_dogrulama.py; HIKAYE §6.10): halka boyu
B_r = 1 nT·cos 2θ, yörüngesi DÜZELTİLMEDEN, σ_d = 1e-5'te alanla doğrusal kısım O rms 90 hedef; O tamamen
"saptırıcı alan hatası ε'un yatay yörüngesi × alanın düşey yörüngesi" çapraz teriminden geliyor.
Burada alan BBA ve yörünge düzeltmesi sırasında da var sayılır ve düşey yörüngesi düzeltilir:
  D1 : saptırıcı konumunda radyal-B dipol düzelticiler (DEFL_BR); akımı polariteyle DÖNMEZ (alanla aynı simetri).
       Ayar + polaritede iki demetin BPM okumasından bulunur, − polaritede AYNEN kalır.
  D1b: D1 gibi tek ayar, ama sert TSVD kesmesiyle (rcond 3e-2): ayar fiziksel boyutta (~0.9 nT rms) kalır.
       (rcond 1e-4'te + polaritede 0.013 μm'ye inmek için ~4.6 nT rms, polariteye özgü bir ayar gerekiyor ve
       − polaritede 0.74 μm kalıyor; 3e-2'de iki polaritede ~0.37 μm.)
  D2 : D1 gibi, ama − polaritede yeniden bulunur (D1'in en iyi hali).
  D3 : kuadrupol içi dipol (≡ merkez kayması, quad_dy); akımı kuadrupolle DÖNER → her polaritede yeniden bulunur.
  D4 : düşey yörünge düzeltilmez; YATAYDA kuadrupol tipi düzeltici yerine saptırıcı alan trimi (elektrostatik,
       iki demette aynı tekme) kullanılır → ε'un yatay yörüngesi (çarpımın öbür çarpanı) küçülür.
Düzeltme: "gerçek makine" (dG deseni 0.002, spin koşularıyla aynı) üzerinde kapalı yörünge ölçülür, nominal model
matrisleriyle TSVD (rcond 1e-4) çözülür, uygulanır, yeniden ölçülür — 3 tekrar (operasyondaki yinelemeli düzeltme).
BPM'ler ideal: BPM ofseti alandan bağımsız bir ayar verir, alanla doğrusal O'ya girmez (gürültü ayrı, burada yok).
Model matrisleri: radyal-B düzeltici tekmesi saptırıcı roll tekmesiyle aynı yerde ve aynı dağılımda → M_Br = a·D_roll;
− polarite: "CCW ≡ CW + polarite çevirme" eşdeğerliği. İkisi de `matris` komutuyla birkaç sütunla doğrulanır.
Düzeltmeler 1 nT için bulunur; −1 nT koşularında işareti çevrilir (her şey doğrusal).

Kullanım: python3 tests/teshis_basibos_duzeltme.py matris [-w 4]   (model matris doğrulaması)
          python3 tests/teshis_basibos_duzeltme.py duzelt [-w 4]   (alan yörüngesi + yinelemeli düzeltme)
          python3 tests/teshis_basibos_duzeltme.py d1b [-w 4]      (D1b ayarı + kalan yörünge)
          python3 tests/teshis_basibos_duzeltme.py kontrol [-w 4]  (halka boyunca kalan yörünge)
          python3 tests/teshis_basibos_duzeltme.py [-w 4] [--sadece D2,D3,D1,D1b,D4]   (spin)
          D4'te desen 0 ve 5 koşulmaz: durum teshis_basibos_dogrulama.py "phi" testiyle birebir aynı (ε + trim = 0,
          qx = q0x − cx); özet onları oradan alır.
          python3 tests/teshis_basibos_duzeltme.py ozet
Çıktılar: sonuclar/basibos_duzeltme_matris.json, sonuclar/basibos_duzeltme.json (ayarlar + yörünge tanısı),
          sonuclar/teshis_basibos_duzeltme.jsonl (spin).
"""
import os, sys, json, argparse, tempfile
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T); BASE = os.path.dirname(REV)
sys.path[:0] = [REV, T]
import teshis_basibos_alan as BA

SON = os.path.join(REV, "sonuclar")
OUT_M = os.path.join(SON, "basibos_duzeltme_matris.json")
OUT_D = os.path.join(SON, "basibos_duzeltme.json")
OUT = os.path.join(SON, "teshis_basibos_duzeltme.jsonl")
NQ = 48
AMP, NH = 1e-9, 2          # alan: 1 nT · cos 2θ
SD_ = 1e-5
SEEDS = range(6)
RCOND = 1e-4
D_BR = 1e-8                # düzeltici sütun pertürbasyonu [T]
D_Q = 1e-7                 # kuadrupol merkez kayması sütun pertürbasyonu [m]
N_ITER = 3
DIRS = {"ccw": -1, "cw": 1}


def dG_true():
    """build_rtrue.dG_pattern(0.002) ile aynı (o modül import edilince cwd değiştiriyor)."""
    g = np.random.default_rng(0).normal(0.0, 0.002, NQ); g[0] = 0.0
    return g


def tsvd(A, y):
    nrm = np.linalg.norm(A, axis=0)
    return (np.linalg.pinv(A / nrm, rcond=RCOND) @ y) / nrm


def orbit_bpm(t):
    """Kapalı yörünge (4D CO + 3 tur) → 48 BPM'de (x, y) [m]. t: amp, direction, gs, dG(bool),
    isteğe bağlı br, qdx, qdy, ex, ey (48'lik listeler)."""
    os.chdir(tempfile.mkdtemp())
    BA._alan(t.get("amp", 0.0), NH)
    import sahte_edm_donmus as SD
    import integrator_rev, false_edm_4d
    import false_edm_mode_scan as FM
    ms = SD.launcher(0.0)
    false_edm_4d._make_state = ms; FM._make_state = ms
    from false_edm_4d import find_co_4d, _T_rev
    z = np.zeros(NQ)
    arr = lambda k: np.asarray(t[k], float) if t.get(k) is not None else z
    cfg = json.load(open(os.path.join(BASE, "params.json"))); cfg["direction"] = float(t["direction"])
    for k in ("g0", "g1", "g2"):
        cfg[k] = float(cfg[k]) * t["gs"]
    fields, y0, beta0, R0_, p_mag, d = FM.setup_fields(cfg)
    integrator_rev.DEFL_DE = arr("ex"); integrator_rev.DEFL_ROLL = arr("ey")
    integrator_rev.DEFL_BR = arr("br"); integrator_rev.DEFL_BV = z
    dG = dG_true() if t.get("dG") else z
    qdx, qdy = arr("qdx"), arr("qdy")
    Tr = _T_rev(fields, beta0, R0_)
    v_co, _ = find_co_4d(fields, p_mag, d, qdx, qdy, z, Tr, n_turns=14, n_iter=2, dG=dG)
    launch = ms(v_co, p_mag, d, [0.0, 0.0, d])
    integrator_rev.integrate_particle(launch, 0.0, 3 * Tr, float(cfg["dt"]), fields=fields, return_steps=10,
                                      quad_dx=qdx, quad_dy=qdy, quad_tilt=z, quad_dG=dG)
    cd = np.loadtxt("cod_data.txt", skiprows=1)
    i = np.array([[k * 8 + 2, k * 8 + 6] for k in range(NQ // 2)]).ravel()
    return (cd[i, 1] * 1e-3).tolist(), (cd[i, 2] * 1e-3).tolist()


def _pool(W, TS):
    with ProcessPoolExecutor(W) as pool:
        return list(pool.map(orbit_bpm, TS))


def model():
    """Nominal model matrisleri (düşey): kuadrupol R, saptırıcı roll D; (yön, polarite) → 48×48."""
    import adim2_deflector as A2
    M = A2.load_mats()["y"]
    m = json.load(open(OUT_M))
    R = {("ccw", 1): M["R_ccw"], ("cw", 1): M["R_cw"], ("ccw", -1): M["R_cw"], ("cw", -1): M["R_ccw"]}
    Br = {(b, p): m["a"][f"{b}_{p:+d}"] * M["D_" + m["kaynak"][f"{b}_{p:+d}"]] for b in DIRS for p in (1, -1)}
    return R, Br


def matris(W):
    """M_Br = a·D_roll ve − polarite eşdeğerliğini birkaç sütunla doğrula (nominal örgü, dG yok)."""
    import adim2_deflector as A2
    M = A2.load_mats()["y"]
    K = (0, 7, 30)
    TS = []
    for b, d in DIRS.items():
        for p in (1, -1):
            TS.append(dict(direction=d, gs=p))
            for k in K:
                br = np.zeros(NQ); br[k] = D_BR
                TS.append(dict(direction=d, gs=p, br=br.tolist()))
        for k in K[:2]:
            q = np.zeros(NQ); q[k] = D_Q
            TS.append(dict(direction=d, gs=-1, qdy=q.tolist()))
    R_ = _pool(W, TS)
    base = {(t["direction"], t["gs"]): np.array(r[1]) for t, r in zip(TS, R_) if "br" not in t and "qdy" not in t}
    col = lambda t, r, dl: (np.array(r[1]) - base[(t["direction"], t["gs"])]) / dl
    out = {"a": {}, "kaynak": {}, "kontrol": []}
    inv = {v: k for k, v in DIRS.items()}
    for b, d in DIRS.items():
        for p in (1, -1):
            # + polaritede aynı yön, − polaritede ters yönün roll matrisi (eşdeğerlik)
            src = b if p == 1 else ("cw" if b == "ccw" else "ccw")
            cols = [(t["br"].index(D_BR), col(t, r, D_BR)) for t, r in zip(TS, R_)
                    if t.get("br") is not None and t["direction"] == d and t["gs"] == p]
            Dm = M["D_" + src]
            a = float(np.mean([c @ Dm[:, k] / (Dm[:, k] @ Dm[:, k]) for k, c in cols]))
            out["a"][f"{b}_{p:+d}"] = a; out["kaynak"][f"{b}_{p:+d}"] = src
            for k, c in cols:
                out["kontrol"].append(dict(aile="Br", yon=b, pol=p, sutun=k, a=float(c @ Dm[:, k] / (Dm[:, k] @ Dm[:, k])),
                                           goreli_hata=float(np.linalg.norm(c - a * Dm[:, k]) / np.linalg.norm(c))))
        Rsrc = M["R_cw"] if b == "ccw" else M["R_ccw"]
        for t, r in zip(TS, R_):
            if t.get("qdy") is not None and t["direction"] == d:
                k = t["qdy"].index(D_Q); c = col(t, r, D_Q)
                out["kontrol"].append(dict(aile="R(-)", yon=b, pol=-1, sutun=k,
                                           goreli_hata=float(np.linalg.norm(c - Rsrc[:, k]) / np.linalg.norm(c))))
    json.dump(out, open(OUT_M, "w"), indent=1)
    print(json.dumps(out, indent=1))


def duzelt(W):
    """Alan yörüngesi + yinelemeli düzeltme (gerçek makine = dG deseni). Ayarlar 1 nT içindir."""
    R, Br = model()
    import adim2_deflector as A2
    Mx = A2.load_mats()["x"]
    combos = [(b, p) for b in DIRS for p in (1, -1)]
    ayar = {"D1": np.zeros(NQ), "D2+": np.zeros(NQ), "D2-": np.zeros(NQ), "D3+": np.zeros(NQ), "D3-": np.zeros(NQ)}
    tani = {"ham": {}}
    # ham alan yörüngesi
    TS = [dict(amp=AMP, direction=DIRS[b], gs=p, dG=True) for b, p in combos]
    for (b, p), r in zip(combos, _pool(W, TS)):
        tani["ham"][f"{b}_{p:+d}"] = np.array(r[1]).tolist()
    stack = lambda key, p: np.r_[np.array(tani[key][f"ccw_{p:+d}"]), np.array(tani[key][f"cw_{p:+d}"])]
    cur = {v: {k: np.array(x) for k, x in tani["ham"].items()} for v in ("D1", "D2", "D3")}
    for it in range(N_ITER):
        # çöz: o anki kalan yörüngeden ek ayar
        Sb = lambda p: np.vstack([Br[("ccw", p)], Br[("cw", p)]])
        Sq = lambda p: np.vstack([R[("ccw", p)], R[("cw", p)]])
        yv = lambda v, p: np.r_[cur[v][f"ccw_{p:+d}"], cur[v][f"cw_{p:+d}"]]
        ayar["D1"] = ayar["D1"] - tsvd(Sb(1), yv("D1", 1))
        ayar["D2+"] = ayar["D2+"] - tsvd(Sb(1), yv("D2", 1))
        ayar["D2-"] = ayar["D2-"] - tsvd(Sb(-1), yv("D2", -1))
        ayar["D3+"] = ayar["D3+"] - tsvd(Sq(1), yv("D3", 1))
        ayar["D3-"] = ayar["D3-"] - tsvd(Sq(-1), yv("D3", -1))
        # yeniden ölç (gerçek makine)
        TS, keys = [], []
        for b, p in combos:
            TS.append(dict(amp=AMP, direction=DIRS[b], gs=p, dG=True, br=ayar["D1"].tolist())); keys.append(("D1", b, p))
            TS.append(dict(amp=AMP, direction=DIRS[b], gs=p, dG=True,
                           br=ayar["D2+" if p == 1 else "D2-"].tolist())); keys.append(("D2", b, p))
            TS.append(dict(amp=AMP, direction=DIRS[b], gs=p, dG=True,
                           qdy=ayar["D3+" if p == 1 else "D3-"].tolist())); keys.append(("D3", b, p))
        for (v, b, p), r in zip(keys, _pool(W, TS)):
            cur[v][f"{b}_{p:+d}"] = np.array(r[1])
        rms = {v: {k: float(np.sqrt(np.mean(x ** 2)) * 1e6) for k, x in cur[v].items()} for v in cur}
        tani[f"iter{it + 1}"] = rms
        print(f"tekrar {it + 1}: BPM'de kalan düşey yörünge rms [μm]", json.dumps(rms), flush=True)
    tani["ham_rms"] = {k: float(np.sqrt(np.mean(np.array(x) ** 2)) * 1e6) for k, x in tani["ham"].items()}
    tani["son"] = {v: {k: x.tolist() for k, x in cur[v].items()} for v in cur}
    # D4: yatayda saptırıcı alan trimi (iki demet yığılı, + polarite modeli); desen başına
    d4 = {}
    for s in SEEDS:
        S = BA._st(SD_, s)
        Dst = np.vstack([Mx["D_ccw"], Mx["D_cw"]])
        cE = -tsvd(Dst, Dst @ S["ex"])
        d4[str(s)] = dict(cE=cE.tolist(), kalan_oran=float(np.linalg.norm(S["ex"] + cE) / np.linalg.norm(S["ex"])))
    json.dump(dict(ayar={k: v.tolist() for k, v in ayar.items()}, tani=tani, d4=d4), open(OUT_D, "w"))
    print("D4: ε + trim / ε oranı:", {s: round(v["kalan_oran"], 6) for s, v in d4.items()})
    print("ayar rms [nT veya nm]:", {k: float(np.std(v) * 1e9) for k, v in ayar.items()})


def d1b(W, rc=3e-2):
    """Tek ayar, sert kesme: + polarite ham yörüngesinden bir adımda; 4 yön×polaritede kalan yörünge ölçülür."""
    global RCOND
    R, Br = model()
    D = json.load(open(OUT_D)); ham = {k: np.array(v) for k, v in D["tani"]["ham"].items()}
    S = np.vstack([Br[("ccw", 1)], Br[("cw", 1)]])
    RCOND, eski = rc, RCOND
    b = -tsvd(S, np.r_[ham["ccw_+1"], ham["cw_+1"]])
    RCOND = eski
    combos = [(bb, p) for bb in DIRS for p in (1, -1)]
    TS = [dict(amp=AMP, direction=DIRS[bb], gs=p, dG=True, br=b.tolist()) for bb, p in combos]
    res = {f"{bb}_{p:+d}": np.array(r[1]) for (bb, p), r in zip(combos, _pool(W, TS))}
    D["ayar"]["D1b"] = b.tolist()
    D["tani"]["D1b_rcond"] = rc
    D["tani"]["D1b"] = {k: float(np.sqrt(np.mean(x ** 2)) * 1e6) for k, x in res.items()}
    D["tani"]["son"]["D1b"] = {k: x.tolist() for k, x in res.items()}
    json.dump(D, open(OUT_D, "w"))
    print("D1b ayar rms [nT]:", float(np.std(b) * 1e9), " BPM'de kalan rms [μm]:", json.dumps(D["tani"]["D1b"]))


def kontrol(W):
    """Halka boyunca (BPM'ler arası dahil) kalan düşey yörünge: ham ve her düzeltme biçimi, 4 yön×polarite."""
    D = json.load(open(OUT_D)); A = {k: np.array(v) for k, v in D["ayar"].items()}
    TS = []
    for b, d in DIRS.items():
        for p in (1, -1):
            for v in ("ham", "D1", "D1b", "D2", "D3"):
                t = dict(N=NH, amp=AMP, direction=d, gs=p, v=v)
                TS.append(t)
    with ProcessPoolExecutor(W) as pool:
        R_ = list(pool.map(_kontrol_task, TS))
    D["kontrol"] = R_
    json.dump(D, open(OUT_D, "w"))
    for r in R_:
        print(f"{r['v']:4s} yön {r['direction']:+d} polarite {r['gs']:+.0f}: y_max {r['y_max_um']:.4f} μm, "
              f"rms {r['y_rms_um']:.4f} μm", flush=True)


def _kontrol_task(t):
    import integrator_rev
    D = json.load(open(OUT_D)); A = {k: np.array(v) for k, v in D["ayar"].items()}
    z = np.zeros(NQ)
    br = A[t["v"]] if t["v"] in ("D1", "D1b") else (A["D2+" if t["gs"] > 0 else "D2-"] if t["v"] == "D2" else z)
    qdy = A["D3+" if t["gs"] > 0 else "D3-"] if t["v"] == "D3" else z
    integrator_rev.DEFL_BR = br; integrator_rev.DEFL_DE = z; integrator_rev.DEFL_ROLL = z
    os.chdir(tempfile.mkdtemp())
    BA._alan(t["amp"], NH)
    import sahte_edm_donmus as SD
    import false_edm_4d
    import false_edm_mode_scan as FM
    ms = SD.launcher(0.0)
    false_edm_4d._make_state = ms; FM._make_state = ms
    from false_edm_4d import find_co_4d, _T_rev
    cfg = json.load(open(os.path.join(BASE, "params.json"))); cfg["direction"] = float(t["direction"])
    for k in ("g0", "g1", "g2"):
        cfg[k] = float(cfg[k]) * t["gs"]
    fields, y0, beta0, R0_, p_mag, d = FM.setup_fields(cfg)
    dG = dG_true(); Tr = _T_rev(fields, beta0, R0_)
    v_co, _ = find_co_4d(fields, p_mag, d, z, qdy, z, Tr, n_turns=14, n_iter=2, dG=dG)
    hist, _, _ = integrator_rev.integrate_particle(ms(v_co, p_mag, d, [0.0, 0.0, d]), 0.0, Tr, float(cfg["dt"]),
                                                   fields=fields, return_steps=3000, quad_dx=z, quad_dy=qdy,
                                                   quad_tilt=z, quad_dG=dG)
    y = np.asarray(hist[:, 1], float)
    return dict(t, y_max_um=float(np.max(np.abs(y)) * 1e6), y_rms_um=float(np.sqrt(np.mean(y ** 2)) * 1e6))


def task(t):
    import integrator_rev
    import kusurlu_polarite as K
    D = json.load(open(OUT_D)); A = {k: np.array(v) for k, v in D["ayar"].items()}
    BA._alan(t["sign"] * AMP, NH)
    S = BA._st(SD_, t["seed"])
    qx, qy, ex, ey = S["q0x"], S["q0y"], S["ex"], S["ey"]
    z = np.zeros(NQ); br = z
    v, p, sg = t["test"], t["gs"], t["sign"]
    if v in ("D1", "D1b"):
        br = sg * A[v]
    elif v == "D2":
        br = sg * A["D2+" if p > 0 else "D2-"]
    elif v == "D3":
        qy = qy + sg * A["D3+" if p > 0 else "D3-"]
    elif v == "D4":
        ex = ex + np.array(D["d4"][str(t["seed"])]["cE"]); qx = qx - S["cx"]
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    integrator_rev.DEFL_BR = np.asarray(br, float); integrator_rev.DEFL_BV = z
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_true(), p)
    return dict(t, f_target=f / 1e-9, w1=w1)


def tasks(sadece):
    return [dict(test=v, seed=s, sign=sg, gs=g, direction=d)
            for v in sadece for s in SEEDS if not (v == "D4" and s in (0, 5))
            for sg in (1, -1) for g in (1.0, -1.0) for d in (-1, 1)]


def key(t):
    return json.dumps({a: t[a] for a in sorted(t) if a not in ("f_target", "w1")})


def ozet():
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")
    if os.path.exists(OUT_D):
        D = json.load(open(OUT_D)); tn = D["tani"]
        print("BPM'de düşey alan yörüngesi rms [μm] (1 nT, N = 2, gerçek makine), yön_polarite:")
        print("  ham        ", {k: round(v, 4) for k, v in tn["ham_rms"].items()})
        for i in range(1, N_ITER + 1):
            if f"iter{i}" in tn:
                for v in ("D1", "D2", "D3"):
                    print(f"  tekrar {i} {v}", {k: round(x, 4) for k, x in tn[f"iter{i}"][v].items()})
        if "D1b" in tn:
            print(f"  D1b (tek adım, rcond {tn['D1b_rcond']:g})", {k: round(x, 4) for k, x in tn["D1b"].items()})
        if "kontrol" in D:
            print("Halka boyunca (BPM'ler arası dahil) düşey yörünge, y_max / rms [μm]:")
            for r in D["kontrol"]:
                print(f"  {r['v']:4s} yön {r['direction']:+d} pol {r['gs']:+.0f}: {r['y_max_um']:.4f} / {r['y_rms_um']:.4f}")
        print("D4: (ε + trim)/ε normu:", {s: round(v["kalan_oran"], 6) for s, v in D["d4"].items()})
        print()
    ham = {}
    for l in open(os.path.join(SON, "teshis_basibos_alan.jsonl")):
        r = json.loads(l)
        if r["test"] == "B" and r.get("N") == 2 and r["sd"] == SD_:
            ham.setdefault((r["seed"], r["sign"], r["gs"]), {})[r["direction"]] = r["f_target"]
    rows = [json.loads(l) for l in open(OUT)] if os.path.exists(OUT) else []
    dog = os.path.join(SON, "teshis_basibos_dogrulama.jsonl")
    if os.path.exists(dog):        # D4, desen 0 ve 5 = doğrulama "phi" testi (aynı durum)
        rows += [dict(r, test="D4") for r in map(json.loads, open(dog)) if r["test"] == "phi"]
    g = {}
    for r in rows:
        g.setdefault((r["test"], r["seed"], r["sign"], r["gs"]), {})[r["direction"]] = r["f_target"]
    Dd = lambda v: (v[1] - v[-1]) / 2 if v and len(v) == 2 else None

    def Ocalc(get):
        v = {(sg, gs): Dd(get(sg, gs)) for sg in (1, -1) for gs in (1.0, -1.0)}
        if None in v.values():
            return None
        Lp = (v[(1, 1.0)] - v[(-1, 1.0)]) / 2; Lm = (v[(1, -1.0)] - v[(-1, -1.0)]) / 2
        return (Lp + Lm) / 2, Lp, Lm
    print("O = ½[D̄(+B) − D̄(−B)], hedef biriminde (1 = 1e-29 e·cm); B_r = 1 nT·cos 2θ, σ_d = 1e-5.")
    O0 = {s: Ocalc(lambda sg, gs: ham.get((s, sg, gs))) for s in SEEDS}
    print("düzeltmesiz (Mac):", {s: round(o[0], 2) for s, o in O0.items() if o}, " rms", round(rms([o[0] for o in O0.values() if o]), 3))
    for v in ("D1", "D1b", "D2", "D3", "D4"):
        Os = {s: Ocalc(lambda sg, gs: g.get((v, s, sg, gs))) for s in SEEDS}
        Os = {s: o for s, o in Os.items() if o}
        if Os:
            print(f"{v}: n={len(Os)}  rms O = {rms([o[0] for o in Os.values()]):.4g}   "
                  f"O = {[round(o[0], 3) for o in Os.values()]}   L+/L- = {[(round(o[1], 3), round(o[2], 3)) for o in Os.values()]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="kos")
    ap.add_argument("-w", type=int, default=4)
    ap.add_argument("--sadece", default="D2,D3,D1,D1b,D4")
    a = ap.parse_args()
    if a.komut == "matris":
        matris(a.w); sys.exit()
    if a.komut == "duzelt":
        duzelt(a.w); sys.exit()
    if a.komut == "d1b":
        d1b(a.w); sys.exit()
    if a.komut == "kontrol":
        kontrol(a.w); sys.exit()
    if a.komut == "ozet":
        ozet(); sys.exit()
    done = {key(r) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    TS_ = [t for t in tasks(a.sadece.split(",")) if key(t) not in done]
    print(len(TS_), "görev", flush=True)
    with ProcessPoolExecutor(a.w) as pool:
        for r in pool.map(task, TS_):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
