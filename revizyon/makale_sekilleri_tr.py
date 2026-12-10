#!/usr/bin/env python3
"""makale_sekilleri_tr.py — Türkçe v3 taslağının (makale_v3_tr.tex) üç şekli, Türkçe etiketlerle (2026-12-10).

Çıktılar (repo kökü; PDF + PNG):
  fig_tr_optik : bir FODO hücresi boyunca β_x, β_y ve eleman şeması (Hakem B1).
                 Fizik makale_sekilleri.py optics() ile aynı.
  fig_tr_mod   : (a) harmoniğe göre simetrik/antisimetrik yörünge kazancı oranı + tan(μ/4) çizgisi + düzgün-odaklama
                 tahmini; (b) tek demet tepki matrisinin tekil değerleri ve simetrik payları (Hakem B3).
                 Fizik makale_sekilleri.py modes() ile aynı.
  fig_tr_cwccw : iki demetin düşey kapalı yörüngesi, antisimetrik ve simetrik desen (10 μm rms). make_orbit_figures.py
                 fig_cwccw_sum ile aynı desenler (seed 7); ek olarak √β-normalize toplam (Denklem toplamfark): ham
                 toplam iki parçayı ayırmaz, normalize toplam ayırır (teshis_yon_paritesi.py, r = √(β_F/β_D)).
Eski İngilizce şekiller (fig_v2_*, fig_orbit_cwccw) değişmez. Bütün sayılar mevcut sonuç ve matris dosyalarından;
C++ izlemesi yapılmaz.
Kullanım (revizyon/ içinden):  python3 makale_sekilleri_tr.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REV = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.dirname(REV)
RES = os.path.join(REV, "sonuclar")
sys.path[:0] = [REV, BASE, os.path.join(BASE, "drift_monitor")]
import makale_sekilleri as MS                     # yalnız stil, renkler ve yardımcılar (OI, COL2, panel)

OI, COL2 = MS.OI, MS.COL2
NQ = 48


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(BASE, f"fig_tr_{name}.{ext}"), bbox_inches="tight")
    plt.close(fig); print("yazıldı fig_tr_" + name)


# ───────────────────────── optik ─────────────────────────
def optik():
    import fodo_lattice as F
    cfg = json.load(open(os.path.join(BASE, "params.json")))
    Ld, Lq, R0, nF = cfg["driftLen"], cfg["quadLen"], cfg["R0"], int(cfg["nFODO"])
    La = np.pi * R0 / nF
    K = cfg["g1"] / F.compute_Brho(F.magic_momentum_proton())
    Kx = F.calibrate_K_x_arc(cfg)
    seq = [("QF", Lq), ("D", Ld), ("A", La), ("D", Ld), ("QD", Lq), ("D", Ld), ("A", La), ("D", Ld)]

    def mat(t, L, pl):
        if t == "QF": return F.thick_quad_matrix(K, L, focusing=(pl == "x"))
        if t == "QD": return F.thick_quad_matrix(K, L, focusing=(pl == "y"))
        if t == "A": return F.arc_matrix(L, Kx if pl == "x" else 0.0)
        return F.drift_matrix(L)

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for pl, col, lab in (("x", OI["blue"], r"$\beta_x$"), ("y", OI["verm"], r"$\beta_y$")):
        M = np.eye(2)
        for t, L in seq:
            M = mat(t, L, pl) @ M
        b0, a0, mu = F.twiss_from_periodic_matrix(M)
        g0 = (1 + a0 ** 2) / b0
        s, bet = [0.0], [b0]; T = np.array([b0, a0, g0]); s0 = 0.0
        for t, L in seq:
            n = 40
            for i in range(n):
                m = mat(t, L / n, pl)
                C, S, Cp, Sp = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
                Tm = np.array([[C * C, -2 * C * S, S * S], [-C * Cp, C * Sp + S * Cp, -S * Sp],
                               [Cp * Cp, -2 * Cp * Sp, Sp * Sp]])
                T = Tm @ T; s0 += L / n; s.append(s0); bet.append(T[0])
        ax.plot(s, bet, color=col, label=lab)
    y0 = -6; s0 = 0.0
    for t, L in seq:
        c = {"QF": OI["blue"], "QD": OI["verm"], "A": OI["orange"], "D": None}[t]
        if c:
            h = 5 if t != "A" else 3
            yy = y0 if t != "QD" else y0 - h
            ax.add_patch(plt.Rectangle((s0, yy if t != "A" else y0 - 1.5), L, h, color=c, lw=0))
        s0 += L
    ax.axhline(y0, color="k", lw=0.5)
    ax.text(s0 * 0.005, y0 + 6, "QF", fontsize=6); ax.text(s0 * 0.48, y0 - 10.5, "QD", fontsize=6)
    ax.text(s0 * 0.2, y0 + 3, "saptırıcı", fontsize=6); ax.text(s0 * 0.7, y0 + 3, "saptırıcı", fontsize=6)
    ax.set_xlabel("bir FODO hücresinde $s$ [m]"); ax.set_ylabel(r"$\beta$ [m]")
    ax.set_ylim(-18, 85); ax.legend(loc="upper center", ncol=2, frameon=False)
    save(fig, "optik")


# ───────────────────────── mod ─────────────────────────
def mod():
    import adim1_bpm_model as A1
    import fodo_lattice as F
    g = json.load(open(os.path.join(RES, "adim5_gain.json")))
    cfg = json.load(open(os.path.join(BASE, "params.json")))
    fig, (axa, axb) = plt.subplots(1, 2, figsize=COL2)
    m = np.arange(13)
    ad = {"x": "yatay", "y": "düşey"}
    for pl, col, mk in (("x", OI["blue"], "o"), ("y", OI["verm"], "s")):
        rs = [next(r for r in g if r["m"] == k and r["kind"] == "sym")[pl]["ccw"] /
              next(r for r in g if r["m"] == k and r["kind"] == "anti")[pl]["ccw"] for k in m]
        axa.plot(m, rs, mk + "-", color=col, ms=3.5, label=f"izlenen, {ad[pl]}")
        b = np.asarray(F.compute_twiss_at_quads(cfg, pl)[0])[:2]
        q = abs(np.sqrt(b[0]) - np.sqrt(b[1])) / (np.sqrt(b[0]) + np.sqrt(b[1]))
        axa.axhline(q, color=col, ls=":", lw=1)
    axa.text(7.2, 0.115, r"$\frac{|\sqrt{\beta_F}-\sqrt{\beta_D}|}{\sqrt{\beta_F}+\sqrt{\beta_D}}$", fontsize=7)
    axa.axhline(0.01, color=OI["grey"], ls="--", lw=1)
    axa.text(0.3, 0.0115, r"düzgün-odaklama tahmini ($\sim$1/100, v1)", fontsize=6.5, color=OI["grey"])
    axa.set_yscale("log"); axa.set_xlabel("hücre harmoniği $m$")
    axa.set_ylabel("kazanç oranı, sim. / antisim."); axa.legend(frameon=False, loc="upper left")
    MS.panel(axa, "(a)")
    for pl, col, mk in (("y", OI["verm"], "s"), ("x", OI["blue"], "o")):
        Rm = A1.R[pl]["ccw"]
        U, s, Vt = np.linalg.svd(Rm)
        frac = np.array([np.linalg.norm(A1.PS @ Vt[i]) ** 2 for i in range(48)])
        sc = axb.scatter(np.arange(1, 49), s / s[0], c=frac, cmap="viridis", vmin=0, vmax=1, s=10,
                         marker=mk, label=ad[pl])
    cb = fig.colorbar(sc, ax=axb, pad=0.01); cb.set_label("simetrik pay $|P_s v_i|^2$", fontsize=7)
    axb.set_yscale("log"); axb.set_xlabel("tekil değer sırası $i$"); axb.set_ylabel("$s_i/s_1$")
    axb.legend(frameon=False, loc="lower left"); MS.panel(axb, "(b)")
    save(fig, "mod")


# ───────────────────────── cwccw ─────────────────────────
def cwccw(seed=7):
    Rc = np.load(os.path.join(BASE, "R_dy_1.npy"))      # CCW
    Rw = np.load(os.path.join(BASE, "R_dy_cw.npy"))     # CW
    Ps = np.zeros((NQ, NQ)); Pa = np.zeros((NQ, NQ))
    for k in range(NQ // 2):
        i, j = 2 * k, 2 * k + 1
        Ps[np.ix_([i, j], [i, j])] = 0.5
        Pa[np.ix_([i, j], [i, j])] = [[0.5, -0.5], [-0.5, 0.5]]
    r = json.load(open(os.path.join(RES, "teshis_yon_paritesi.json")))["y"]["simanti"]["norm_r"]
    F = np.arange(NQ) % 2 == 0
    wc = np.where(F, 1.0, r); ww = np.where(F, r, 1.0)    # √β normalizasyonu (QF'e göre bağıl)
    rng = np.random.default_rng(seed)

    def make(P):
        q = P @ rng.uniform(-1, 1, NQ)
        q *= 10e-6 / np.std(q)
        return Rc @ q, Rw @ q

    ya = make(Pa); ys = make(Ps)                        # make_orbit_figures.fig_cwccw_sum ile aynı sıra
    um = 1e6; bpm = np.arange(NQ)
    fig, axs = plt.subplots(1, 2, figsize=COL2, sharey=True)
    out = {}
    for ax, (yc, yw), ad, lab in ((axs[0], ya, "antisimetrik desen", "(a)"), (axs[1], ys, "simetrik desen", "(b)")):
        ca = np.corrcoef(yw, yc)[0, 1]
        ham = yc + yw; nrm = wc * yc + ww * yw
        ax.axhline(0, color="k", lw=0.6, alpha=0.5)
        ax.plot(bpm, yc * um, "-", color=OI["blue"], lw=1.1, label="CCW demeti")
        ax.plot(bpm, yw * um, "-", color=OI["orange"], lw=1.1, label="CW demeti")
        ax.plot(bpm, ham * um, "-", color=OI["grey"], lw=1.6, label="ham toplam")
        ax.plot(bpm, nrm * um, "-", color="k", lw=2.0, label=r"$\sqrt{\beta}$-normalize toplam")
        ax.set_title(f"{ad}\n" + r"korelasyon$(y_\mathrm{CW},y_\mathrm{CCW})$" + f" = {ca:+.2f}", fontsize=8)
        ax.set_xlabel("halka boyunca BPM sırası")
        MS.panel(ax, lab)
        out[ad] = dict(korelasyon=float(ca), ham_toplam_bolu_tek=float(np.std(ham) / np.std(yc)),
                       normalize_toplam_bolu_tek=float(np.std(nrm) / np.std(yc)))
    axs[0].set_ylabel(r"düşey kapalı yörünge [$\mu$m]")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=7)
    save(fig, "cwccw")
    print("  r =", round(r, 3), json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    os.chdir(REV)
    optik(); mod(); cwccw()
