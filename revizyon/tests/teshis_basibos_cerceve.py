#!/usr/bin/env python3
"""teshis_basibos_cerceve.py — Saptırıcı radyal-B düzelticisinin (DEFL_BR) yön modeli kalan sahte EDM'i mi yaratıyor?

Gözlem (teshis_basibos_duzeltme.py, 2026-12): başıboş alan B_r = 1 nT·cos 2θ'nın düşey yörüngesi düzeltildikten sonra
alanla doğrusal kısım O:
  D3 (kuadrupol içi düzeltici)          : rms 0.16  (düzeltmesiz 90 → yörünge bastırmasıyla orantılı)
  D1b, D2 (saptırıcı radyal-B düzeltici): rms ~19   (iki ayar çok farklı, kalan yörünge 8 kat farklı, O aynı)
Şüphe: integrator_rev.cpp DEFL_BR'yi saptırıcı boyunca SABİT GLOBAL X yönünde uygular. Yay 0–7.5° uzandığından
alanın −sin φ kadarı (ortalama ~%6.5) boyuna (B_s) bileşendir. B_s, ε'un yarattığı yatay spin bileşenini düşeye
çevirebilir → ε × düzeltici çarpımı, yörüngeden bağımsız. Gerçek bir dağıtık radyal düzeltici her noktada radyaldir.
Test: aynı görevler (D1b ayarı, aynı desen), düzeltici YEREL RADYAL derlenmiş motorla
(-DDUZELTICI_RADYAL → lib_integrator_rev_radyal.so). Yörünge etkisi cos φ ≥ 0.991 kadar değişir → ayar geçerli kalır.
O düşerse: ~19'luk artık model artefaktıdır.
SONUÇ (2026-12-09, D1b desen 0/1): −26.41 → −0.017, −19.07 → 0.404 → artık ARTEFAKT (doğrulandı).
Eski ayarlar radyal motorda geçerli: D2 kalan BPM yörüngesi 0.013 → 0.017 μm, D1b 0.365 → 0.365 μm (yeniden çözülmedi).

Kullanım: python3 tests/teshis_basibos_cerceve.py [-w 4] [--sadece D1b] [--desen 0,1]
          python3 tests/teshis_basibos_cerceve.py ozet
Çıktı: sonuclar/teshis_basibos_cerceve.jsonl
"""
import os, sys, json, argparse

os.environ["INTEGRATOR_REV_LIB"] = "lib_integrator_rev_radyal.so"     # her import'tan ÖNCE
import numpy as np
from concurrent.futures import ProcessPoolExecutor

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
import teshis_basibos_duzeltme as BD

OUT = os.path.join(BD.SON, "teshis_basibos_cerceve.jsonl")


def task(t):
    import integrator_rev
    assert integrator_rev.lib_name == "lib_integrator_rev_radyal.so", integrator_rev.lib_name
    return dict(BD.task(t), motor="radyal")


def ozet():
    def O_of(path, filt):
        g = {}
        for r in map(json.loads, open(path)):
            if filt(r):
                g.setdefault((r["test"], r["seed"], r["sign"], r["gs"]), {})[r["direction"]] = r["f_target"]
        out = {}
        for (v, s) in {(k[0], k[1]) for k in g}:
            D = {}
            for sg in (1, -1):
                for gs in (1.0, -1.0):
                    d = g.get((v, s, sg, gs), {})
                    if len(d) == 2:
                        D[(sg, gs)] = (d[1] - d[-1]) / 2
            if len(D) == 4:
                Lp = (D[(1, 1.0)] - D[(-1, 1.0)]) / 2; Lm = (D[(1, -1.0)] - D[(-1, -1.0)]) / 2
                out[(v, s)] = ((Lp + Lm) / 2, Lp, Lm)
        return out
    eski = O_of(BD.OUT, lambda r: True)
    yeni = O_of(OUT, lambda r: True) if os.path.exists(OUT) else {}
    rms = lambda v: float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")
    print("O (hedef birimi; B_r = 1 nT·cos 2θ, σ_d = 1e-5), aynı ayar ve desen:")
    print("  düzeltici global-X (eski motor, ARTEFAKT) → yerel radyal (tanı motoru)")
    for k in sorted(yeni):
        e = eski.get(k)
        print(f"  {k[0]:3s} desen {k[1]}: {e[0] if e else float('nan'):9.3f} → {yeni[k][0]:9.3f}"
              f"   (L+/L− radyal: {yeni[k][1]:.3f}/{yeni[k][2]:.3f})")
    print("Özet (rms, desenler üstünden):")
    for v in ("D1", "D1b", "D2"):
        y = [o[0] for (vv, s), o in yeni.items() if vv == v]
        e = [o[0] for (vv, s), o in eski.items() if vv == v]
        if y:
            print(f"  {v:3s}: radyal n={len(y)} rms {rms(y):.3f}  |  global-X n={len(e)} rms {rms(e):.3f}")
    for v in ("D3", "D4"):      # düzelticisi DEFL_BR değil → motor seçiminden bağımsız (ana dosyadan)
        e = [o[0] for (vv, s), o in eski.items() if vv == v]
        if e:
            print(f"  {v:3s}: n={len(e)} rms {rms(e):.3f}  (DEFL_BR kullanmaz; ana dosya)")
    print("  (D4 desen 0, 5 ve düzeltmesiz referans için: python3 tests/teshis_basibos_duzeltme.py ozet)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("komut", nargs="?", default="kos")
    ap.add_argument("-w", type=int, default=4)
    ap.add_argument("--sadece", default="D1b")
    ap.add_argument("--desen", default="0,1")
    a = ap.parse_args()
    if a.komut == "ozet":
        ozet(); sys.exit()
    desen = {int(x) for x in a.desen.split(",")}
    done = {BD.key({k: v for k, v in r.items() if k != "motor"}) for r in map(json.loads, open(OUT))} \
        if os.path.exists(OUT) else set()
    TS = [t for t in BD.tasks(a.sadece.split(",")) if t["seed"] in desen and BD.key(t) not in done]
    print(len(TS), "görev", flush=True)
    with ProcessPoolExecutor(a.w) as pool:
        for r in pool.map(task, TS):
            open(OUT, "a").write(json.dumps(r) + "\n")
            print(r, flush=True)
    ozet()
