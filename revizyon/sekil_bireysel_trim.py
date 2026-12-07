#!/usr/bin/env python3
"""sekil_bireysel_trim.py — rapor_bireysel_trim için özet şekli. Sayılar raporda belgelenen hesaplardan
(birlesik_senaryo tasarım tanısı, σ_d = 1e-5, 4 desen; kusurlu_polarite σ_d taraması). Çıktı: fig_bireysel_trim.{png,pdf}"""
import os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9))
a = ax[0]
lab = ["düzeltme\nyok", "iki demet\nkuadrupol+ortak", "iki demet\ntam fit", "iki demet\ntam fit + trim"]
v8 = [0.523, 0.082, 0.420, 0.420]; v7 = [0.523, 0.765, 0.433, 0.433]
x = np.arange(4)
a.bar(x - 0.18, v8, 0.36, color="#0072B2", label=r"bağımsız saptırıcı kayması $10^{-8}$/20 dk")
a.bar(x + 0.18, v7, 0.36, color="#E69F00", label=r"$10^{-7}$/20 dk")
a.set_xticks(x); a.set_xticklabels(lab, fontsize=7)
a.set_ylabel(r"ardışık koşular arası kuadrupol değişimi ($\mu$m)")
a.set_title("(a) yer hareketi + BPM + saptırıcı kayması", fontsize=8); a.set_ylim(0, 1.0); a.legend(frameon=False, fontsize=6.5, loc="upper left")
b = ax[1]
sd = np.array([1e-6, 1e-5, 3e-5, 1e-4])
b.loglog(sd, [0.70, 2.9, 11, 38], "o-", color="#595959", label="trim yok")
b.loglog(sd, [0.20, 1.9, 6.4, 21], "s-", color="#009E73", label="iki demet fit + bireysel trim")
b.axhline(1, color="#D55E00", ls="--", lw=0.8)
b.set_xlabel(r"statik saptırıcı hatası $\sigma_d$"); b.set_ylabel(r"kalan sahte EDM $\bar D$ (hedefin katı)")
b.set_title(r"(b) koşular arası $10^{-7}$ saptırıcı kayması, polarite çevrili", fontsize=8)
b.legend(frameon=False, fontsize=6.5)
fig.tight_layout()
base = os.path.dirname(os.path.abspath(__file__))
for e in ("png", "pdf"):
    fig.savefig(os.path.join(base, f"fig_bireysel_trim.{e}"), dpi=200, bbox_inches="tight")
print("ok")
