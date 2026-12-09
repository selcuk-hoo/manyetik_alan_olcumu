#!/usr/bin/env python3
"""teshis_yon_paritesi.py — Saptırıcı hatalarının yörüngedeki kör yönleri "iki demete aynı" (yön-çift) sınıfta mı?

Soru (2026-12-09, simetrik/antisimetrik çerçevesi tartışması, seçenek A): HIKAYE §6 madde 2'ye göre BPM'ler
kuadrupole bağlıyken (ρ = 1) iki demetli [kuadrupol | saptırıcı] fit matrisinin 96 yönünden 47'si kör. Yorum:
kör durumlarda demet bütün kuadrupol merkezlerinden geçer, kapalı yörüngeye manyetik kuvvet etmez; yörüngeyi
yalnız elektrik alanları (iki demete aynı etki eden, yön-çift kuvvet) belirler → iki demet aynı yolu izler,
ikinci demet bilgi eklemez. v1'in "BPM ofseti iki yörüngenin toplamında simetrik bileşenle karışır" argümanının
saptırıcıya karşılığı. Bu betik yalnız tepki matrisleriyle (izlenen, nominal model) sınar:
  1) Kör yön sayısı (ρ = 1 ve ρ = 0).
  2) Kör yönlerde: demet–kuadrupol uzaklığı u (iki demette) ~0 mı; iki demetin yörüngesi aynı mı;
     kuadrupol deseninin simetrik payı.
  3) Doğrudan: rastgele saptırıcı hatası e için kuadrupoller CCW demeti merkezlerden geçecek biçimde
     ayarlanınca (u_CCW = 0) CW demeti de kendiliğinden merkezlerden geçiyor mu?
  4) Tepki matrislerinin yön paritesi: kuadrupol R (CW ≈ −CCW, yön-tek), saptırıcı D (CW ≈ +CCW, yön-çift).
Kullanım: python3 tests/teshis_yon_paritesi.py   (saniyeler; spin yok)
Çıktı: sonuclar/teshis_yon_paritesi.json
"""
import os, sys, json
import numpy as np

T = os.path.dirname(os.path.abspath(__file__)); REV = os.path.dirname(T)
sys.path[:0] = [REV, T]
os.chdir(REV)
import adim2_deflector as A2

N = 48
I = np.eye(N)
Ps = np.zeros((N, 24)); Pa = np.zeros((N, 24))
for k in range(24):
    Ps[2 * k, k] = Ps[2 * k + 1, k] = 1 / np.sqrt(2)
    Pa[2 * k, k] = 1 / np.sqrt(2); Pa[2 * k + 1, k] = -1 / np.sqrt(2)
nf = np.linalg.norm
symfrac = lambda v: float(nf(Ps.T @ v) ** 2 / nf(v) ** 2)
corr = lambda A, B: float(np.sum(A * B) / (nf(A) * nf(B)))


def main():
    M = A2.load_mats(); out = {}
    for pl in ("x", "y"):
        m = M[pl]; Rc, Rw, Dc, Dw = m["R_ccw"], m["R_cw"], m["D_ccw"], m["D_cw"]
        o = {"R_CW_CCW_korelasyon": corr(Rc, Rw), "D_CW_CCW_korelasyon": corr(Dc, Dw)}
        for rho in (1, 0):
            off = I if rho == 1 else 0.0
            A = np.block([[Rc - off, Dc], [Rw - off, Dw]])
            cn = nf(A, axis=0); An = A / cn
            U, s, Vt = np.linalg.svd(An)
            rel = s / s[0]
            kor = rel < 1e-3
            o[f"rho{rho}"] = {"kor_yon_sayisi_1e-3": int(kor.sum()), "kor_yon_sayisi_1e-4": int((rel < 1e-4).sum()),
                              "kosul": float(s[0] / s[-1]), "en_kucuk_5": rel[-5:].tolist()}
            if rho == 1 and kor.any():
                V = (Vt[kor] / cn).T               # fiziksel birimlere (kuadrupol m, saptırıcı bağıl/rad)
                uu, ayni, sim, simall = [], [], [], []
                for v in V.T:
                    dq, e = v[:N], v[N:]
                    xc = Rc @ dq + Dc @ e; xw = Rw @ dq + Dw @ e
                    uu.append(max(nf(xc - dq), nf(xw - dq)) / nf(dq))
                    ayni.append(nf(xc - xw) / nf(xc))
                    sim.append(symfrac(dq))
                o["rho1"]["kor_yonlerde"] = {
                    "u_bagil_maks": float(np.max(uu)), "iki_demet_yorunge_farki_bagil_maks": float(np.max(ayni)),
                    "kuadrupol_simetrik_payi_ortalama": float(np.mean(sim)),
                    "kuadrupol_simetrik_payi_min": float(np.min(sim))}
                Vg = (Vt[~kor] / cn).T
                o["rho1"]["kor_olmayan_yonlerde_simetrik_pay_ortalama"] = float(np.mean([symfrac(v[:N]) for v in Vg.T]))
        # 3) doğrudan: rastgele e, CCW'yi merkezlerden geçir, CW'ye bak
        rng = np.random.default_rng(7); res = []
        for _ in range(20):
            e = rng.normal(0, 1e-5, N); e -= e.mean()
            dq = np.linalg.solve(Rc - I, -Dc @ e)          # u_CCW = 0
            uw = (Rw - I) @ dq + Dw @ e
            x_free = Dc @ e                                 # düzeltmesiz CCW yörüngesi (karşılaştırma ölçeği)
            res.append((nf(uw) / nf(x_free), symfrac(dq)))
        r = np.array(res)
        o["dogrudan"] = {"u_CW_bolu_duzeltmesiz_yorunge_medyan": float(np.median(r[:, 0])),
                         "u_CW_bolu_duzeltmesiz_yorunge_maks": float(np.max(r[:, 0])),
                         "gizleyen_kuadrupol_deseni_simetrik_pay_medyan": float(np.median(r[:, 1]))}
        out[pl] = o
    json.dump(out, open(os.path.join(REV, "sonuclar", "teshis_yon_paritesi.json"), "w"), indent=1)
    for pl, o in out.items():
        print(f"\n{pl} düzlemi")
        print(f"  yön paritesi: kuadrupol R, CW ile CCW korelasyonu {o['R_CW_CCW_korelasyon']:+.3f} (yön-tek);"
              f" saptırıcı D {o['D_CW_CCW_korelasyon']:+.3f} (yön-çift)")
        for rho in (1, 0):
            r = o[f"rho{rho}"]
            print(f"  ρ = {rho}: kör yön (göreli tekil değer < 1e-3) {r['kor_yon_sayisi_1e-3']}, (< 1e-4) "
                  f"{r['kor_yon_sayisi_1e-4']}; koşul {r['kosul']:.3g}")
        k = o["rho1"].get("kor_yonlerde")
        if k:
            print(f"  ρ = 1 kör yönlerde: u/|Δq| maks {k['u_bagil_maks']:.1e}; iki demet yörünge farkı (bağıl) maks "
                  f"{k['iki_demet_yorunge_farki_bagil_maks']:.1e}; kuadrupol deseninin simetrik payı ort "
                  f"{k['kuadrupol_simetrik_payi_ortalama']:.3f} (min {k['kuadrupol_simetrik_payi_min']:.3f}); "
                  f"kör olmayan yönlerde {o['rho1']['kor_olmayan_yonlerde_simetrik_pay_ortalama']:.3f}")
        d = o["dogrudan"]
        print(f"  doğrudan (20 rastgele e): CCW merkezlerden geçirilince CW'nin u'su / düzeltmesiz yörünge: medyan "
              f"{d['u_CW_bolu_duzeltmesiz_yorunge_medyan']:.1e}, maks {d['u_CW_bolu_duzeltmesiz_yorunge_maks']:.1e};"
              f" gizleyen kuadrupol deseninin simetrik payı medyan {d['gizleyen_kuadrupol_deseni_simetrik_pay_medyan']:.3f}")


if __name__ == "__main__":
    main()
