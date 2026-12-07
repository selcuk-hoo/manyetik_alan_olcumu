#!/usr/bin/env python3
"""birlesik_senaryo.py — Birleşik senaryo (HIKAYE_VE_NOTASYON.md §2 madde 5, §6 madde 7).

Omarov şeması: 20 dk'lık koşular, kuadrupol polaritesi her koşuda çevrilir (+, −, +, − ...); bir gün = 72 koşu
= 36 çift. Kalan sahte EDM her çift için D̄ = ½(D₊ + D₋), D = ½(f_CW − f_CCW) (hedef biriminde).

Başlangıç (t = 0, BBA sonrası): statik saptırıcı hatası σ_d (alan ε ve roll φ, ortalaması çıkarılmış);
düzelticiler demeti kuadrupol merkezlerinden geçirir (teshis_statik_saptirici.state); BBA artığı 0.3 μm.
Koşular arası kusurlar (hepsi birlikte, her 20 dk):
  kuadrupol  : ATL yer hareketi, A = 1e-5 μm²/(s·m) (adim6_time.atl_step ile aynı üreteç)
  BPM        : BPM–kuadrupol göreli kayması δ, 0.2 μm/√gün (rastgele yürüyüş)
  saptırıcı  : bağımsız ε, φ rastgele yürüyüş, adım r_i (1e-8 ya da 1e-7 / 20 dk; ortalaması çıkarılır)
               ortak alan ε_c rastgele yürüyüş, adım 1e-6 / 20 dk (yüksek gerilim kaynağı; tahmin)
  gradyan    : her koşuda |g| → |g|(1 + η), η ~ N(0, 1e-4)
  ortalama roll her koşuda sıfırlanır (Omarov'un ortak düşey trimi).
İzleyici (her koşudan önce, okumaların önceki koşudan bu yana değişimiyle; BPM'ler kuadrupole rijit bağlı,
ρ = 1; 14 nm gürültü; model nominal, gerçek makine %0.2 gradyan hatalı):
  A : yok (yalnız Omarov birleşimi)
  B : tek demet  — [R_ccw − I, D_ccw·1]: kuadrupol düzeltmesi + ortak kaynak ayarı
  C : iki demet  — [R_b − I, D_b·1] iki demetle: kuadrupol düzeltmesi + ortak kaynak ayarı
Spin (C++ donmuş spin): günün 6 çiftinde (çift 0, 7, 14, 21, 28, 35), her koşuda CW ve CCW.
Kapsam: (σ_d ∈ {1e-6, 1e-5, 3e-5}) × (A, C) × seed 0–3, r_i = 1e-8; ek: B (σ_d = 1e-5), r_i = 1e-7
(σ_d = 1e-5; A, C). Toplam 36 yapılandırma × 24 izleme = 864 görev.
Varsayımlar: ATL'nin rijit modları (m=0,1) çıkarılır, kalanı kuadrupollerin saptırıcılara göre göreli hareketi
sayılır (saptırıcılar ayrıca taşınmaz; ihtiyatlı); izleyici eşiği B 3e-3, C 1e-2;
gradyan hatası deseni tek ve sabittir; polarite değişimi anlıktır.
Çıktı: sonuclar/birlesik_senaryo.jsonl (izleme), sonuclar/birlesik_senaryo_lin.json (yörünge zaman serileri).
Kullanım:  python3 birlesik_senaryo.py lin      # yörünge düzeyi tanı (hızlı)
           python3 birlesik_senaryo.py edm -w 10
           python3 birlesik_senaryo.py ozet
"""
import os, sys, json, argparse
import numpy as np

REV = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [REV, os.path.join(REV, "tests")]
NQ = 48
DT = 1200.0
N_RUN = 72
SPIN_PAIRS = (0, 7, 14, 21, 28, 35)
P = dict(sig_bba=0.3e-6, r_delta=0.2e-6 / np.sqrt(86400.0), r_c=1e-6, eta=1e-4, sig_n=14e-9,
         rc={"B": 3e-3, "C": 1e-2})   # izleyici başına TSVD eşiği: gün sonu kayma birikimini en aza indiren değer
OUT = os.path.join(REV, "sonuclar", "birlesik_senaryo.jsonl")
OUT_LIN = os.path.join(REV, "sonuclar", "birlesik_senaryo_lin.json")


def configs():
    C = []
    for sd in (1e-6, 1e-5, 3e-5):
        for mon in ("A", "C"):
            for s in range(4):
                C.append(dict(sig_d=sd, mon=mon, r_i=1e-8, seed=s))
    for s in range(4):
        C.append(dict(sig_d=1e-5, mon="B", r_i=1e-8, seed=s))
        for mon in ("A", "C"):
            C.append(dict(sig_d=1e-5, mon=mon, r_i=1e-7, seed=s))
    return C


_M = {}


def mats():
    if not _M:
        import adim2_deflector as A2
        from build_rtrue import path as rtp
        M = A2.load_mats(); I = np.eye(NQ); one = np.ones(NQ)
        for pl, rk, dk in (("x", "dx", "eps"), ("y", "dy", "roll")):
            m = M[pl]
            T = {b: np.load(rtp(rk, b, 0.002)) for b in ("ccw", "cw")}
            TD = {b: np.load(A2.DPATH(dk, b, 0.002)) for b in ("ccw", "cw")}
            # izleyici modelleri (nominal); son sütun ortak saptırıcı sütunu (yalnız x düzleminde anlamlı)
            colc = {b: (m["D_" + b] @ one) for b in ("ccw", "cw")}
            if pl == "x":
                SB = np.hstack([m["R_ccw"] - I, colc["ccw"][:, None]])
                SC = np.hstack([np.vstack([m["R_ccw"] - I, m["R_cw"] - I]), np.r_[colc["ccw"], colc["cw"]][:, None]])
            else:
                SB = m["R_ccw"] - I
                SC = np.vstack([m["R_ccw"] - I, m["R_cw"] - I])
            pinv = lambda A, rc: (np.linalg.pinv(A / np.linalg.norm(A, axis=0), rcond=rc) / np.linalg.norm(A, axis=0)[:, None])
            _M[pl] = dict(T=T, TD=TD, PB=pinv(SB, P["rc"]["B"]), PC=pinv(SC, P["rc"]["C"]))
    return _M


def simulate(cfg):
    """Koşu başına gerçek durum listesi: (qx, qy, ex, ey, gs) — q: etkin kuadrupol kaçıklığı (gerçek konum −
    düzeltici kayması), e: saptırıcı alan/roll hataları; gs: gradyan ölçeği (polarite × (1+η))."""
    import teshis_statik_saptirici as TS
    import adim6_time as A6
    import adim4_correlated as A4
    M = mats(); I = np.eye(NQ)
    sd, mon, r_i, seed = cfg["sig_d"], cfg["mon"], cfg["r_i"], cfg["seed"]
    e, c = TS.state(seed, sd)
    rng = np.random.default_rng(130_000 + seed)
    q = {pl: c[pl] + rng.normal(0, P["sig_bba"], NQ) for pl in ("x", "y")}
    e = {pl: e[pl].copy() for pl in ("x", "y")}
    runs = []; ser = dict(q_rms=[], ec=[])
    q_bba = {pl: q[pl].copy() for pl in q}
    ec = 0.0
    for k in range(N_RUN):
        if k > 0:
            # ATL; rijit modlar (m=0,1) iki düzlemde de çıkarılır: uzun dalgalı yer hareketi saptırıcıları da taşır
            dq = {pl: A4.remove_plane(A6.atl_step(rng, pl, DT), "y") for pl in ("x", "y")}
            dd = {pl: rng.normal(0, P["r_delta"] * np.sqrt(DT), NQ) for pl in ("x", "y")}
            de = {}
            for pl in ("x", "y"):
                v = rng.normal(0, r_i, NQ); de[pl] = v - v.mean()
            dc = rng.normal(0, P["r_c"])
            de["x"] = de["x"] + dc
            # izleyici: okumaların değişimi (ρ = 1: BPM kuadrupolle birlikte hareket eder, δ ayrıca)
            corr = {"x": np.zeros(NQ), "y": np.zeros(NQ)}; corr_c = 0.0
            if mon in ("B", "C"):
                for pl in ("x", "y"):
                    m = M[pl]
                    yb = {b: (m["T"][b] - I) @ dq[pl] - dd[pl] + m["TD"][b] @ de[pl] + rng.normal(0, P["sig_n"], NQ)
                          for b in ("ccw", "cw")}
                    if mon == "B":
                        est = m["PB"] @ yb["ccw"]
                    else:
                        est = m["PC"] @ np.r_[yb["ccw"], yb["cw"]]
                    corr[pl] = est[:NQ]
                    if pl == "x":
                        corr_c = est[NQ]
            for pl in ("x", "y"):
                q[pl] = q[pl] + dq[pl] - corr[pl]
                e[pl] = e[pl] + de[pl]
            e["x"] = e["x"] - corr_c
            ec = ec + dc - corr_c
        e["y"] = e["y"] - e["y"].mean()                 # Omarov ortak düşey trimi
        pol = 1.0 if k % 2 == 0 else -1.0
        gs = pol * (1.0 + rng.normal(0, P["eta"]))
        runs.append((q["x"].copy(), q["y"].copy(), e["x"].copy(), e["y"].copy(), float(gs)))
        # u: demetin kuadrupol merkezlerine uzaklığı (iki demet, iki düzlem; gerçek matrislerle): u = T q + TD e − q
        u = {(pl, bm): M[pl]["T"][bm] @ q[pl] + M[pl]["TD"][bm] @ e[pl] - q[pl] for pl in ("x", "y") for bm in ("ccw", "cw")}
        if k > 0:
            ser.setdefault("du", []).append(float(np.sqrt(np.mean([np.mean((u[kk] - u_prev[kk]) ** 2) for kk in u]))))
        u_prev = u
        rx = A4.remove_plane(q["x"] - q_bba["x"], "x"); ry = A4.remove_plane(q["y"] - q_bba["y"], "y")
        ser["q_rms"].append(float(np.sqrt((np.mean(rx ** 2) + np.mean(ry ** 2)) / 2)))
        ser["ec"].append(float(ec))
    return runs, ser


def ckey(cfg):
    return f"{cfg['sig_d']:.0e}_{cfg['mon']}_{cfg['r_i']:.0e}_{cfg['seed']}"


def lin():
    out = {}
    for cfg in configs():
        _, ser = simulate(cfg)
        out[ckey(cfg)] = dict(cfg, **ser)
        print(f"{ckey(cfg):22s} kuadrupol kayması (BBA'ya göre, düzlem çıkarılmış) 1 sa {ser['q_rms'][3]*1e6:.3f}"
              f"  24 sa {ser['q_rms'][-1]*1e6:.3f} μm;  koşular arası Δu medyan {np.median(ser['du'])*1e6:.3f} μm;"
              f"  kalan ortak ε {ser['ec'][-1]:+.1e}", flush=True)
    json.dump(out, open(OUT_LIN, "w"))


def _task(t):
    import integrator_rev
    import kusurlu_polarite as K
    from build_rtrue import dG_pattern
    qx, qy, ex, ey, gs = t.pop("_state")
    integrator_rev.DEFL_DE = np.asarray(ex, float); integrator_rev.DEFL_ROLL = np.asarray(ey, float)
    f, w1 = K.measure(np.asarray(qx), np.asarray(qy), t["direction"], dG_pattern(0.002), gs)
    return dict(t, gs=gs, f_target=f / 1e-9, w1=w1)


def edm(workers):
    from concurrent.futures import ProcessPoolExecutor
    done = set()
    if os.path.exists(OUT):
        done = {(r["key"], r["run"], r["direction"]) for r in map(json.loads, open(OUT))}
    T = []
    for cfg in configs():
        key = ckey(cfg); runs = None
        for p in SPIN_PAIRS:
            for k in (2 * p, 2 * p + 1):
                for d in (-1, 1):
                    if (key, k, d) in done:
                        continue
                    if runs is None:
                        runs, _ = simulate(cfg)
                    qx, qy, ex, ey, gs = runs[k]
                    T.append(dict(cfg, key=key, run=k, direction=d,
                                  _state=(qx.tolist(), qy.tolist(), ex.tolist(), ey.tolist(), gs)))
    print(f"{len(T)} görev", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(_task, T):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r["key"], "koşu", r["run"], "yön", r["direction"], f"f={r['f_target']:.4g}", flush=True)
    ozet()


def ozet():
    rows = [json.loads(l) for l in open(OUT)]
    f = {}
    for r in rows:
        f.setdefault((r["key"], r["run"]), {})[r["direction"]] = r["f_target"]
    D = {k: (v[1] - v[-1]) / 2 for k, v in f.items() if len(v) == 2}
    groups = {}
    for cfg in configs():
        key = ckey(cfg)
        pairs = [(D[(key, 2 * p)] + D[(key, 2 * p + 1)]) / 2 for p in SPIN_PAIRS
                 if (key, 2 * p) in D and (key, 2 * p + 1) in D]
        if pairs:
            g = (cfg["sig_d"], cfg["mon"], cfg["r_i"])
            groups.setdefault(g, []).append(np.array(pairs))
    print("D̄ (hedef biriminde). Çift başına: |D̄| medyan / maks; gün ortalaması: |ortalama D̄| (desen başına)")
    for g in sorted(groups, key=str):
        allp = np.concatenate(groups[g]); means = [abs(np.mean(a)) for a in groups[g]]
        print(f"σ_d={g[0]:.0e} izleyici={g[1]} r_i={g[2]:.0e}: n_çift={len(allp)}  |D̄| medyan {np.median(np.abs(allp)):.3g}"
              f"  maks {np.max(np.abs(allp)):.3g}  hedefi aşan {np.sum(np.abs(allp) > 1)}  |gün ort.| "
              f"{np.round(means, 3)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["lin", "edm", "ozet"])
    ap.add_argument("-w", type=int, default=10); a = ap.parse_args()
    {"lin": lin, "edm": lambda: edm(a.w), "ozet": ozet}[a.mode]()
