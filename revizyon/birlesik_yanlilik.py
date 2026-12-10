#!/usr/bin/env python3
"""birlesik_yanlilik.py — Birleşik senaryo v2'nin yanlılık ek koşusu (2026-12-10).

Amaç: makale §5. Mac v4'te (4 desen) iki demet izleyiciyle (C) σ_d = 1e-5'te gün ortalaması D̄ = +1.03 ± 0.62 nrad/s
çıktı: hedef düzeyinde, ama sıfırla da uyumlu (1.7σ). Bu koşu aynı yapılandırmayı (σ_d = 1e-5, izleyici C,
r_i = 1e-8) yeni desenlerde koşar; 16 desende standart hata ~0.3'e iner (tahmin). Hizmet ettiği hakem soruları:
A1 (saptırıcı hatalarının rolü) ve A3; makalede "σ_d ≲ 1e-5 yeterli" cümlesi.

Fizik ve analiz birlesik_senaryo_v2.py ile birebir aynıdır (simulate, üçlü, gün ortalaması); bu dosya yalnız desen
aralığını ve çıktı dosyasını seçtirir. Böylece iki makine farklı desen aralıklarını ayrı dosyalara yazar, git'te
çakışma olmaz.

Kullanım (revizyon/ içinden):
   python3 birlesik_yanlilik.py edm --desen 4-9   --out sonuclar/birlesik_yanlilik_kont.jsonl -w 4   # bu konteyner
   python3 birlesik_yanlilik.py edm --desen 10-15 --out sonuclar/birlesik_yanlilik_mac.jsonl  -w 8   # Mac
   python3 birlesik_yanlilik.py ozet      # v2 (desen 0–3) + bütün birlesik_yanlilik_*.jsonl birlikte
"""
import os, sys, json, glob, argparse
import numpy as np

CWD0 = os.getcwd()   # import zinciri (build_rtrue) çalışma dizinini değiştirir; göreli --out buna göre çözülür

REV = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [REV, os.path.join(REV, "tests")]
import birlesik_senaryo_v2 as V2

BS = V2.BS
CFG0 = dict(sig_d=1e-5, mon="C", r_i=1e-8)


def desenler(s):
    a, b = (int(x) for x in s.split("-"))
    return range(a, b + 1)


def edm(workers, seeds, out):
    from concurrent.futures import ProcessPoolExecutor
    done = set()
    if os.path.exists(out):
        done = {(r["key"], r["run"], r["direction"]) for r in map(json.loads, open(out))}
    T = []
    for s in seeds:
        cfg = dict(CFG0, seed=s); key = V2.ckey(cfg); runs = None
        for s0 in V2.STARTS:
            for k in (s0, s0 + 1, s0 + 2):
                for d in (-1, 1):
                    if (key, k, d) in done:
                        continue
                    if runs is None:
                        runs = V2.simulate(cfg)
                    qx, qy, ex, ey, gs = runs[k]
                    T.append(dict(cfg, grup="yanlilik", key=key, run=k, direction=d,
                                  _state=(qx.tolist(), qy.tolist(), ex.tolist(), ey.tolist(), gs)))
    print(f"{len(T)} görev (desen {seeds.start}–{seeds.stop - 1}) → {out}", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for r in pool.map(BS._task, T):
            open(out, "a").write(json.dumps(r) + "\n")
            print(r["key"], "koşu", r["run"], "yön", r["direction"], f"f={r['f_target']:.4g}", flush=True)
    ozet()


def ozet():
    files = [V2.OUT] + sorted(glob.glob(os.path.join(REV, "sonuclar", "birlesik_yanlilik_*.jsonl")))
    f = {}
    for fn in files:
        if not os.path.exists(fn):
            continue
        for r in map(json.loads, open(fn)):
            if (r["sig_d"], r["mon"], r["r_i"]) != (CFG0["sig_d"], CFG0["mon"], CFG0["r_i"]):
                continue
            f.setdefault((r["seed"], r["run"]), {})[r["direction"]] = r["f_target"]
    D = {k: (v[1] - v[-1]) / 2 for k, v in f.items() if len(v) == 2}
    seeds = sorted({s for s, _ in D})
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    print("σ_d = 1e-5, izleyici C (iki demet), r_i = 1e-8. D̄ üçlü = ¼[D(+) + 2D(−) + D(+)], nrad/s.")
    gun, allt = [], []
    for s in seeds:
        tri = [(D[(s, k)] + 2 * D[(s, k + 1)] + D[(s, k + 2)]) / 4 for k in V2.STARTS
               if all((s, k + i) in D for i in range(3))]
        if not tri:
            continue
        tri = np.array(tri); allt += list(tri)
        se = float(np.std(tri, ddof=1) / np.sqrt(len(tri))) if len(tri) > 1 else float("nan")
        gun.append((s, len(tri), float(tri.mean()), se))
    if not gun:
        print("henüz sonuç yok"); return
    m = np.array([g[2] for g in gun]); full = np.array([g[1] == len(V2.STARTS) for g in gun])
    print("desen başına gün ort. ± s.h. (üçlü sayısı): "
          + ", ".join(f"{s}: {mu:+.3g}±{se:.2g} ({n})" for s, n, mu, se in gun))
    allt = np.array(allt)
    print(f"üçlü {len(allt)}, rastgele rms {rms(allt):.3g} (deney sonu ÷√4e4: {rms(allt) / np.sqrt(V2.N_CIFT):.2g})")
    for ad, sec in (("bütün desenler", np.ones(len(m), bool)), ("yalnız tam günler", full)):
        mm = m[sec]
        if len(mm) > 1:
            se = float(np.std(mm, ddof=1) / np.sqrt(len(mm)))
            print(f"yanlılık ({ad}, n = {len(mm)}): {mm.mean():+.3g} ± {se:.2g}  → %95 üst sınır |D̄| ≲ "
                  f"{abs(mm.mean()) + 2 * se:.2g}")
    se_g = np.array([g[3] for g in gun])
    if len(m) > 2 and np.all(se_g > 0):
        # Tek makinede yanlılık: desenler (makineler) arası gerçek dağılım τ, DerSimonian–Laird kestirimi.
        # Deney tek makinede yapılır; ilgili büyüklük ortalama değil, bu dağılımdır.
        w = 1 / se_g ** 2; mw = np.sum(w * m) / w.sum(); Q = float(np.sum(w * (m - mw) ** 2)); k = len(m)
        tau = np.sqrt(max(0.0, (Q - (k - 1)) / (w.sum() - np.sum(w ** 2) / w.sum())))
        big = [(int(g[0]), g[2], g[3]) for g in gun if abs(g[2]) > 3 * g[3]]
        print(f"makineden makineye: Q = {Q:.1f} (serbestlik {k - 1}), τ_DL = {tau:.2g} nrad/s; "
              f">3σ desenler: " + (", ".join(f"{s}: {mu:+.3g}±{se:.2g}" for s, mu, se in big) or "yok"))
    if len(m) > 3:
        rng = np.random.default_rng(0)
        b = [rng.choice(m, len(m)).mean() for _ in range(4000)]
        print(f"bootstrap (desenler üzerinden) %2.5–97.5: {np.percentile(b, 2.5):+.3g} … {np.percentile(b, 97.5):+.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["edm", "ozet"])
    ap.add_argument("-w", type=int, default=4)
    ap.add_argument("--desen", default="4-9")
    ap.add_argument("--out", default=os.path.join(REV, "sonuclar", "birlesik_yanlilik_kont.jsonl"))
    a = ap.parse_args()
    if a.mode == "edm":
        edm(a.w, desenler(a.desen), os.path.join(CWD0, a.out))   # mutlak yol olduğu gibi kalır
    else:
        ozet()
