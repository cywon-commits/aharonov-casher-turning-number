"""Draw the five figures of the manuscript from ../data/ into ../manuscript/figures/ (vector PDF).

Run compute_data.py first.  Figures are drawn at their final width (3.375 in, Fig. 1 at 7.0 in).
"""
import json
import pathlib

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = pathlib.Path(__file__).resolve().parent.parent
D = ROOT / "data"
F = ROOT / "manuscript" / "figures"
F.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "legend.frameon": False, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.5,
    "mathtext.fontset": "stix", "font.family": "STIXGeneral",
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})
COLW, TEXTW = 3.375, 7.0
CU, CL, CG = "#0072B2", "#D55E00", "#6B6B6B"   # field of fixed direction, field following the path, neutral


def save(fig, name):
    fig.savefig(F / (name + ".pdf"))
    plt.close(fig)


def arrow(ax, p, q, color, lw=0.9, scale=6):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=scale, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


# ---------------- Fig. 1: schematic ----------------
fig = plt.figure(figsize=(TEXTW, 2.25))
axa = fig.add_axes([0.0, 0.0, 0.40, 1.0])
axb = fig.add_axes([0.42, 0.0, 0.28, 1.0])
axc = fig.add_axes([0.72, 0.0, 0.28, 1.0])
for ax in (axa, axb, axc):
    ax.set_aspect("equal")
    ax.axis("off")
t = np.linspace(0, 2 * np.pi, 400, endpoint=False)


def wire(ax, x, y, x0, idx, scale=0.30):
    """Closed curve with arrows along b = z x t."""
    ax.plot(np.append(x, x[0]) + x0, np.append(y, y[0]), color="k", lw=1.2)
    dx, dy = np.gradient(x), np.gradient(y)
    n = np.hypot(dx, dy)
    tx, ty = dx / n, dy / n
    for i in idx:
        arrow(ax, (x[i] + x0, y[i]), (x[i] + x0 - scale * ty[i], y[i] + scale * tx[i]), CU)
    return tx, ty


idx = np.arange(0, 400, 33)[:12]
xc, yc = np.cos(t), np.sin(t)
tx, ty = wire(axa, xc, yc, 0.0, idx)
i0 = idx[1] + 16
arrow(axa, (xc[i0], yc[i0]), (xc[i0] + 0.42 * tx[i0], yc[i0] + 0.42 * ty[i0]), "k")
axa.text(xc[i0] + 0.52 * tx[i0] + 0.10, yc[i0] + 0.52 * ty[i0] + 0.02, r"$\hat{t}$", ha="center", va="center")
axa.text(0.40, 0.20, r"$\hat{b}$", color=CU, ha="center", va="center")
x8, y8 = 1.25 * np.sin(t), 1.25 * np.sin(t) * np.cos(t) * 1.3
wire(axa, x8, y8, 3.05, np.arange(8, 400, 33))
axa.text(0.0, -1.32, r"$T=1$", ha="center", va="top")
axa.text(3.05, -1.32, r"$T=0$", ha="center", va="top")
axa.add_patch(Circle((1.55, 1.05), 0.11, fill=False, lw=0.8, color="k"))
axa.plot([1.55], [1.05], "k.", ms=3)
axa.text(1.73, 1.05, r"$\hat{E}$", va="center")
axa.set_xlim(-1.45, 4.6)
axa.set_ylim(-1.75, 1.5)

az, el = np.deg2rad(-65), np.deg2rad(18)          # orthographic view of the unit sphere
nv = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
e1 = np.array([-np.sin(az), np.cos(az), 0])
e2 = np.cross(nv, e1)


def proj(p):
    p = np.atleast_2d(p)
    return p @ e1, p @ e2, p @ nv


def path(ax, P, color, lw=1.3):
    X, Y, Zd = proj(P)
    for m_, ls in [(Zd >= -1e-9, "-"), (Zd < -1e-9, (0, (2, 1.5)))]:
        ax.plot(np.where(m_, X, np.nan), Y, ls=ls, color=color, lw=lw)


def sphere(ax):
    ax.add_patch(Circle((0, 0), 1, fill=False, lw=0.7, color=CG))
    ph = np.linspace(0, 2 * np.pi, 300)
    X, Y, Zd = proj(np.stack([np.cos(ph), np.sin(ph), 0 * ph], -1))
    for m_, ls in [(Zd >= 0, "-"), (Zd < 0, ":")]:
        ax.plot(np.where(m_, X, np.nan), Y, ls, color=CG, lw=0.5)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.45, 1.5)


def arrow3(ax, p, color, label, off=(0.06, 0.04), lw=1.0):
    X, Y, _ = proj(p)
    arrow(ax, (0, 0), (X[0], Y[0]), color, lw=lw, scale=7)
    ax.text(X[0] + off[0], Y[0] + off[1], label, color=color, ha="left", va="bottom")


ph = np.linspace(0, 2 * np.pi, 400)
sphere(axb)                                        # homogeneous field tilted by 35 degrees
be = np.deg2rad(35)
Eh = np.array([np.sin(be), 0, np.cos(be)])
u1 = np.array([0, 1.0, 0])
u2 = np.cross(Eh, u1)
path(axb, np.cos(ph)[:, None] * u1 + np.sin(ph)[:, None] * u2, CU)
arrow3(axb, 1.25 * Eh, "k", r"$\hat{E}$")
arrow3(axb, np.cos(0.9) * u1 + np.sin(0.9) * u2, CU, r"$\hat{b}$", off=(0.05, -0.02), lw=0.9)
axb.text(0, -1.2, r"uniform $\mathbf{E}$:  $\hat{b}\perp\hat{E}$,  $\gamma=\pi T_\perp$", ha="center", va="top", color=CU)

sphere(axc)                                        # line charge tilted by 45 degrees
th = np.deg2rad(45)
fl = 0.5 * np.sin(2 * th) * np.cos(ph) / (np.cos(th) ** 2 * np.cos(ph) ** 2 + np.sin(ph) ** 2)
B = np.stack([fl * np.cos(ph), fl * np.sin(ph), np.ones_like(ph)], -1)
B /= np.linalg.norm(B, axis=1)[:, None]
X, Y, _ = proj(B[:201])
axc.fill(X, Y, color=CL, alpha=0.18, lw=0)
path(axc, B[:201], CL)
Xb, Yb, _ = proj(B[150])
arrow(axc, (0, 0), (Xb[0], Yb[0]), CL, scale=7)
axc.text(Xb[0] - 0.10, Yb[0] - 0.30, r"$\hat{b}$", color=CL, ha="right", va="center")
axc.text(0, -1.2, r"tilted line charge:  $\gamma=-\Omega/2$", ha="center", va="top", color=CL)
for x_, s_ in [(0.005, "(a)"), (0.425, "(b)"), (0.725, "(c)")]:
    fig.text(x_, 0.97, s_, va="top", ha="left", fontsize=8)
save(fig, "fig1_symmetry")

# ---------------- Fig. 2: sign set by the turning number of the projected curve ----------------
d = pd.read_csv(D / "curves.csv")
sh = json.load(open(D / "curves_shapes.json"))
n = len(d)
fig = plt.figure(figsize=(COLW, 2.75))
gs = fig.add_gridspec(2, n, height_ratios=[0.8, 2.2], hspace=0.05, wspace=0.05, left=0.15, right=0.99, top=0.99, bottom=0.26)
ax = fig.add_subplot(gs[1, :])
ax.axhline(0, color=CG, lw=0.5)
for i, rw in d.iterrows():
    axt = fig.add_subplot(gs[0, i])
    r = np.array(sh[rw.curve])
    r = np.vstack([r, r[:1]])
    axt.plot(r[:, 0], r[:, 1], color=("k" if rw.planar else CU), lw=0.8)
    axt.set_aspect("equal")
    axt.axis("off")
    axt.margins(0.12)
    ax.plot([i - 0.32, i + 0.32], [rw.pred_Re] * 2, "-", color="k", lw=1.0)
    ax.plot([i], [rw.ReZ], "o" if rw.planar else "s", mfc="none", mec=("k" if rw.planar else CU), mew=0.9, ms=4.5)
    ax.text(i, 0.0, rf"$T_\perp\!=\!{int(rw.T_perp)}$", ha="center", va="center", fontsize=7, bbox=dict(fc="w", ec="none", pad=0.6))
ax.set_xlim(-0.6, n - 0.4)
ax.set_ylim(-1.25, 1.25)
ax.set_yticks([-1, 0, 1])
ax.set_ylabel(r"$\mathrm{Re}\,\langle Z\rangle$")
ax.set_xticks(range(n))
ax.set_xticklabels([c.replace(" ", "\n") for c in d.curve], fontsize=7)
ax.tick_params(axis="x", length=0, top=False)
save(fig, "fig2_curves")

# ---------------- Fig. 3: geometric phase versus tilt ----------------
d = pd.read_csv(D / "tilt_phase.csv")
fig, ax = plt.subplots(figsize=(COLW, 2.45))
ax.plot(d.theta_deg, d.pred_unif / np.pi, "-", color=CU)
ax.plot(d.theta_deg, d.gamma_unif / np.pi, "o", mfc="none", mec=CU, mew=0.9, label="homogeneous field")
ax.plot(d.theta_deg, d.pred_line / np.pi, "--", color=CL)
ax.plot(d.theta_deg, d.gamma_line / np.pi, "s", mfc="none", mec=CL, mew=0.9, label="line charge")
ax.axhline(1, color=CG, lw=0.5, ls=":")
ax.axhline(0, color=CG, lw=0.5, ls=":")
ax.set_xlabel(r"Tilt angle $\theta$ (deg)")
ax.set_ylabel(r"Adiabatic phase $\gamma/\pi$")
ax.set_xlim(-3, 90)
ax.set_ylim(-0.32, 1.12)
ax.legend(loc="center left", bbox_to_anchor=(0.02, 0.52), handletextpad=0.3)
save(fig, "fig3_tilt")

# ---------------- Fig. 4: Landau-Zener crossover ----------------
la = pd.read_csv(D / "lz_single.csv")
lb = pd.read_csv(D / "lz_loops.csv")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(COLW, 4.1), gridspec_kw=dict(hspace=0.38))
xx = np.linspace(0, 2.15, 200)
a1.plot(xx, np.exp(-np.pi * xx), "k-", label=r"$e^{-\pi x}$")
for K, mk, c in [(20, "o", "#9a9a9a"), (50, "s", "#5a5a5a"), (200, "^", "k")]:
    g = la[(la.K == K) & (la.x <= 2.1)]
    a1.plot(g.x, g.P, mk, mfc="none", mec=c, mew=0.8, label=rf"$k_0r={K}$")
a1.set_yscale("log")
a1.set_ylim(1e-3, 1.5)
a1.set_xlim(-0.05, 2.2)
a1.set_xlabel(r"$x=k_0r\cos^2\theta$")
a1.set_ylabel(r"Flip probability $P$")
a1.legend(loc="upper right")
a1.text(-0.19, 1.04, "(a)", transform=a1.transAxes, va="top")
xg = np.linspace(0, 3, 300)
a2.plot(xg, 1 - np.exp(-np.pi * xg), "k-", label=r"$1-e^{-\pi x}$")
for (name, K), g in lb.groupby(["curve", "K"]):
    g = g[g.x <= 3]
    c = "k" if name == "circle" else "#7a7a7a"
    mk = "o" if name == "circle" else "D"
    lab = ("circle" if name == "circle" else "figure eight") + rf", $k_0r={int(K)}$"
    a2.plot(g.x, g.absZ, mk, ms=3.2, mfc=(c if K == 60 else "none"), mec=c, mew=0.8, label=lab)
a2.set_xlabel(r"$x=k_0r\cos^2\theta$")
a2.set_ylabel(r"Adiabatic weight $|\langle Z\rangle|$")
a2.set_xlim(-0.08, 3.05)
a2.set_ylim(-0.03, 1.08)
a2.legend(loc="lower right")
a2.text(-0.19, 1.04, "(b)", transform=a2.transAxes, va="top")
save(fig, "fig4_crossover")

# ---------------- Fig. 5: ring in a tilted homogeneous field ----------------
d = pd.read_csv(D / "ring_tilted.csv")
fig, axs = plt.subplots(3, 1, figsize=(COLW, 3.7), sharex=True, gridspec_kw=dict(hspace=0.12))
for ax, td, lab in zip(axs, [0, 45, 67.5], ["(a)", "(b)", "(c)"]):
    g = d[d.theta_deg == td]
    ax.plot(g.A0, g.half_trace, "-", color=CU, lw=0.8)
    if td > 0:
        ax.plot(g.A0, g.envelope, "--", color="k", lw=0.8)
    ax.axhline(-1, color=CG, lw=0.5, ls=":")
    ax.set_ylim(-1.2, 1.75)
    ax.set_xlim(0, 15)
    ax.set_yticks([-1, 0, 1])
    ax.text(0.02, 0.95, rf"{lab} $\theta={td:g}^\circ$", transform=ax.transAxes, ha="left", va="top")
    ax.axvspan(0, 3.5, ymax=(1.12 + 1.2) / 2.95, color=CG, alpha=0.12, lw=0)
axs[1].set_ylabel(r"$\frac{1}{2}\mathrm{Tr}\,U=\cos\varphi_{\rm AC}$")
axs[2].set_xlabel(r"Coupling $A_0=k_0R$")
save(fig, "fig5_ring")
print("figures written to", F)
