#!/usr/bin/env python3
"""birlesik_senaryo_v2.py — Birleşik senaryo, polarite çevirmeli şema; sıra etkisi giderilmiş analiz (2026-12-09).

birlesik_senaryo.py'nin (2026-12-07) fiziği aynen korunur: 20 dk'lık koşular, polarite her koşuda çevrilir
(+, −, +, − ...), bir gün = 72 koşu; statik saptırıcı hatası σ_d; koşular arasında ATL yer hareketi, BPM–kuadrupol
göreli kayması δ, bağımsız ve ortak saptırıcı kaymaları, her koşuda rastgele gradyan farkı η ~ N(0, 1e-4),
ortalama roll her koşuda sıfırlanır (Omarov'un ortak trimi); izleyici A (yok), B (tek demet), C (iki demet),
BPM'ler kuadrupole bağlı (ρ = 1), 14 nm gürültü. Ayrıntı: birlesik_senaryo.py başı.

Değişenler (HIKAYE §6 madde 9 son notu; notlar/DEVIR_NOTU_2026-12-09.md §5.3):
 1) SIRA ETKİSİ. Eski analiz yalnız (+,−) çiftlerini kullanıyordu; − koşusu hep + koşusundan 20 dk sonra
    geldiğinden zamanla biriken kayma "polariteye bağlı" gibi görünürdü. Şimdi spin üçlülerde ölçülür
    (2p, 2p+1, 2p+2 = +, −, +) ve iki komşu çift birlikte kullanılır:
        D̄_üçlü = ½[D̄(2p, 2p+1) + D̄(2p+1, 2p+2)] = ¼[D(2p) + 2·D(2p+1) + D(2p+2)],
    zamanla doğrusal kaymayı tam söndürür (+−−+ sırasıyla eşdeğer). Sıraya bağlı kısım ayrıca raporlanır:
        ½[D̄(+,−) − D̄(−,+)].
 2) ÇIKTI. Çift başına değer yerine: üçlü başına D̄ (rms = çiftten çifte rastgele dağılım; deney sonunda
    N = 4e4 çiftte rms/√N'ye iner), desen (makine) başına gün ortalaması ± standart hata (yanlılık tahmini).
 3) EŞLEŞTİRME. İzleyicinin gürültü çekimleri ayrı bir üreteçten gelir; böylece aynı desende A, B, C aynı yer
    hareketi, δ, saptırıcı kayması ve η dizisini görür (eski betikte izleyici gürültüsü ana üreteci tüketiyordu).
 4) ÖNCELİK GRUPLARI (her biri 4 desen):
    cekirdek: σ_d = 1e-5; izleyici A, B, C; r_i = 1e-8
    stres   : σ_d = 1e-5; A, C; r_i = 1e-7 (bağımsız saptırıcı kayması 10 kat)
    sigma   : σ_d = 1e-6 ve 3e-5; A, C; r_i = 1e-8
Spin: günde 6 üçlü (başlangıç koşuları 0, 14, 28, 42, 56, 68), her koşuda CW ve CCW → yapılandırma başına 36 görev.
Çıktı: sonuclar/birlesik_senaryo_v2.jsonl.  Kullanım:
   python3 birlesik_senaryo_v2.py plan                          # görev sayıları ve süre tahmini
   python3 birlesik_senaryo_v2.py edm -w 8 [--grup cekirdek,stres,sigma]
   python3 birlesik_senaryo_v2.py ozet
"""
import os, sys, json, argparse
import numpy as np

REV = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [REV, os.path.join(REV, "tests")]
import birlesik_senaryo as BS

NQ = BS.NQ
N_RUN = BS.N_RUN
P = BS.P
STARTS = (0, 14, 28, 42, 56, 68)          # üçlü başlangıçları (hep + koşusu)
N_CIFT = 4e4                              # deney boyunca polarite çifti sayısı (HIKAYE §6 madde 8)
OUT = os.path.join(REV, "sonuclar", "birlesik_senaryo_v2.jsonl")
SEEDS = range(4)


def groups():
    G = {"cekirdek": [], "stres": [], "sigma": []}
    for mon in ("A", "B", "C"):
        G["cekirdek"] += [dict(sig_d=1e-5, mon=mon, r_i=1e-8, seed=s) for s in SEEDS]
    for mon in ("A", "C"):
        G["stres"] += [dict(sig_d=1e-5, mon=mon, r_i=1e-7, seed=s) for s in SEEDS]
    for sd in (1e-6, 3e-5):
        for mon in ("A", "C"):
            G["sigma"] += [dict(sig_d=sd, mon=mon, r_i=1e-8, seed=s) for s in SEEDS]
    return G


def simulate(cfg):
    """birlesik_senaryo.simulate ile aynı; tek fark izleyici gürültüsünün ayrı üreteçten gelmesi (eşleştirme)."""
    import teshis_statik_saptirici as TS
    import adim6_time as A6
    import adim4_correlated as A4
    M = BS.mats(); I = np.eye(NQ)
    sd, mon, r_i, seed = cfg["sig_d"], cfg["mon"], cfg["r_i"], cfg["seed"]
    e, c = TS.state(seed, sd)
    rng = np.random.default_rng(130_000 + seed)
    rng_n = np.random.default_rng(150_000 + seed)          # izleyici gürültüsü (yalnız B, C)
    q = {pl: c[pl] + rng.normal(0, P["sig_bba"], NQ) for pl in ("x", "y")}
    e = {pl: e[pl].copy() for pl in ("x", "y")}
    runs = []
    for k in range(N_RUN):
        if k > 0:
            dq = {pl: A4.remove_plane(A6.atl_step(rng, pl, BS.DT), "y") for pl in ("x", "y")}
            dd = {pl: rng.normal(0, P["r_delta"] * np.sqrt(BS.DT), NQ) for pl in ("x", "y")}
            de = {}
            for pl in ("x", "y"):
                v = rng.normal(0, r_i, NQ); de[pl] = v - v.mean()
            dc = rng.normal(0, P["r_c"])
            de["x"] = de["x"] + dc
            corr = {"x": np.zeros(NQ), "y": np.zeros(NQ)}; corr_c = 0.0
            if mon in ("B", "C"):
                for pl in ("x", "y"):
                    m = M[pl]
                    yb = {b: (m["T"][b] - I) @ dq[pl] - dd[pl] + m["TD"][b] @ de[pl] + rng_n.normal(0, P["sig_n"], NQ)
                          for b in ("ccw", "cw")}
                    est = m["PB"] @ yb["ccw"] if mon == "B" else m["PC"] @ np.r_[yb["ccw"], yb["cw"]]
                    corr[pl] = est[:NQ]
                    if pl == "x":
                        corr_c = est[NQ]
            for pl in ("x", "y"):
                q[pl] = q[pl] + dq[pl] - corr[pl]
                e[pl] = e[pl] + de[pl]
            e["x"] = e["x"] - corr_c
        e["y"] = e["y"] - e["y"].mean()                 # Omarov ortak düşey trimi
        pol = 1.0 if k % 2 == 0 else -1.0
        gs = pol * (1.0 + rng.normal(0, P["eta"]))
        runs.append((q["x"].copy(), q["y"].copy(), e["x"].copy(), e["y"].copy(), float(gs)))
    return runs


def ckey(cfg):
    return BS.ckey(cfg)


def tasks(grup, done):
    G = groups(); T = []
    for g in grup:
        for cfg in G[g]:
            key = ckey(cfg); runs = None
            for s0 in STARTS:
                for k in (s0, s0 + 1, s0 + 2):
                    for d in (-1, 1):
                        if (key, k, d) in done:
                            continue
                        if runs is None:
                            runs = simulate(cfg)
                        qx, qy, ex, ey, gs = runs[k]
                        T.append(dict(cfg, grup=g, key=key, run=k, direction=d,
                                      _state=(qx.tolist(), qy.tolist(), ex.tolist(), ey.tolist(), gs)))
    return T


def plan():
    G = groups()
    for g, cs in G.items():
        n = len(cs) * len(STARTS) * 3 * 2
        print(f"{g:9s}: {len(cs)} yapılandırma, {n} görev; -w 8 ile ~{n * 6 / 8 / 60:.1f} sa (görev başına ~6 dk, tahmin)")
    print("Bir yapılandırmanın durum üretimi (hızlı) deneniyor ...")
    r = simulate(G["cekirdek"][2 * 4])         # C, desen 0
    print("  koşu sayısı", len(r), " ilk/son gs:", round(r[0][4], 6), round(r[-1][4], 6))


def edm(workers, grup):
    from concurrent.futures import ProcessPoolExecutor
    done = set()
    if os.path.exists(OUT):
        done = {(r["key"], r["run"], r["direction"]) for r in map(json.loads, open(OUT))}
    T = tasks(grup, done)
    print(f"{len(T)} görev ({','.join(grup)})", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(BS._task, T):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r["key"], "koşu", r["run"], "yön", r["direction"], f"f={r['f_target']:.4g}", flush=True)
    ozet()


def ozet():
    if not os.path.exists(OUT):
        print("henüz sonuç yok"); return
    f = {}
    for r in map(json.loads, open(OUT)):
        f.setdefault((r["key"], r["run"]), {})[r["direction"]] = r["f_target"]
    D = {k: (v[1] - v[-1]) / 2 for k, v in f.items() if len(v) == 2}
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if len(a) else float("nan")
    print("D̄ = ½(D₊ + D₋), D = ½(f_CW − f_CCW), nrad/s (1 nrad/s ≙ 1e-29 e·cm). Üçlü: ¼[D(+) + 2D(−) + D(+)] (sıra etkisi"
          " söner).\nrastgele: üçlüden üçlüye rms (çift başına; deney sonunda ÷√N, N = 4e4); yanlılık: desen başına gün"
          " ortalaması ± std. hata; sıra: ½[D̄(+,−) − D̄(−,+)] ortalaması.")
    G = groups()
    for g, cs in G.items():
        grp = {}
        for cfg in cs:
            key = ckey(cfg)
            tri, order = [], []
            for s0 in STARTS:
                ks = (s0, s0 + 1, s0 + 2)
                if all((key, k) in D for k in ks):
                    d0, d1, d2 = (D[(key, k)] for k in ks)
                    tri.append((d0 + 2 * d1 + d2) / 4)
                    order.append(((d0 + d1) / 2 - (d1 + d2) / 2) / 2)
            if tri:
                grp.setdefault((cfg["sig_d"], cfg["mon"], cfg["r_i"]), []).append((cfg["seed"], np.array(tri), np.array(order)))
        for (sd, mon, ri), L in sorted(grp.items(), key=lambda x: (x[0][0], x[0][2], x[0][1])):
            allt = np.concatenate([t for _, t, _ in L]); allo = np.concatenate([o for _, _, o in L])
            gun = [(s, float(np.mean(t)), float(np.std(t, ddof=1) / np.sqrt(len(t))) if len(t) > 1 else float("nan"))
                   for s, t, _ in L]
            m = np.array([x[1] for x in gun])
            bias_se = float(np.std(m, ddof=1) / np.sqrt(len(m))) if len(m) > 1 else float("nan")
            print(f"[{g}] σ_d={sd:.0e} izleyici={mon} r_i={ri:.0e}: desen {len(L)}, üçlü {len(allt)} | rastgele rms "
                  f"{rms(allt):.3g} (deney sonu {rms(allt) / np.sqrt(N_CIFT):.2g}) | |D̄| medyan {np.median(np.abs(allt)):.3g}"
                  f" maks {np.max(np.abs(allt)):.3g} hedef-üstü {int(np.sum(np.abs(allt) > 1))} | yanlılık "
                  f"{np.mean(m):+.3g} ± {bias_se:.2g} | sıra {np.mean(allo):+.3g} (rms {rms(allo):.3g})")
            print("      desen başına gün ort. ± s.h.: " + ", ".join(f"{s}: {mu:+.3g}±{se:.2g}" for s, mu, se in gun))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plan", "edm", "ozet"])
    ap.add_argument("-w", type=int, default=8)
    ap.add_argument("--grup", default="cekirdek,stres,sigma")
    a = ap.parse_args()
    if a.mode == "plan":
        plan()
    elif a.mode == "edm":
        edm(a.w, [g for g in a.grup.split(",") if g])
    else:
        ozet()
