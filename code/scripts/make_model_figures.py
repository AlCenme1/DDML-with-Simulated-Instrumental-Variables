"""Figura 1 (mapa de regimenes con el modelo nuevo) y figura de contraste
modelo vs datos.

Uso (desde la carpeta de salidas):
  python3 scripts/make_model_figures.py dfba_out \
      salinibacter_fuentes_carbono_ordenado.csv \
      placa_YE_16-23oct_formato_largo.csv
"""
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap

d_dir, carbon_csv, plate_csv = sys.argv[1], sys.argv[2], sys.argv[3]
fams = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({"font.family": "Inter" if "Inter" in fams else "DejaVu Sans",
                     "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8f98",
                     "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "pdf.fonttype": 42})
NAVY, ORANGE, TEAL, GRAY, RED = "#1f4e79", "#c46a1b", "#2a8c82", "#8a8f98", "#9b2335"
MU, K, LAG, X0 = 0.0398, 0.2008, 21.1, 0.01
ETA = (0.775, 1.139, 1.056)
REP_COL = (ORANGE, TEAL, "#7a5195")


def letter(ax, l, x=-0.12):
    ax.text(x, 1.04, "(%s)" % l, transform=ax.transAxes, fontweight="bold",
            fontsize=12, va="bottom")


def grid(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ Fig. 1
P = pd.read_csv(f"{d_dir}/shadow_prices.csv")
S = pd.read_csv(f"{d_dir}/dfba_supplemented.csv")
T = pd.read_csv(f"{d_dir}/dfba_trajectories_pilot.csv")
rows = [("EX_arg__L_e", "Arginine"), ("EX_asn__L_e", "Asparagine"),
        ("EX_lys__L_e", "Lysine"), ("EX_glu__L_e", "Glutamate"),
        ("EX_asp__L_e", "Aspartate"), ("EX_ala__L_e", "Alanine"),
        ("EX_ser__L_e", "Serine"), ("EX_pro__L_e", "Proline"),
        ("EX_glyc_e", "Glycerol"), ("EX_pyr_e", "Pyruvate"),
        ("EX_ac_e", "Acetate"), ("EX_glc__D_e", "Glucose")]
groups = [(0, 3, "Essential\namino acids", RED), (3, 8, "Other amino\nacids", NAVY),
          (8, 12, "Supplements\nand sugars", TEAL)]
from matplotlib.colors import LogNorm
M = np.array([P[e].values for e, _ in rows])
Mn = np.ma.masked_less_equal(M, 1e-9)          # theta = 0 (no limitante) en blanco
cmap = LinearSegmentedColormap.from_list("w2r", ["#fbe3da", "#f4a582", "#d6604d", "#67001f"])
cmap.set_bad("#ffffff")
switch = P.t[(P.EX_glyc_e <= 1e-9)].min()

fig = plt.figure(figsize=(12, 7.2))
gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], width_ratios=[1, 1],
                      hspace=0.42, wspace=0.28)
a = fig.add_subplot(gs[0, :])
im = a.imshow(Mn, aspect="auto", cmap=cmap, norm=LogNorm(vmin=0.05, vmax=M.max()),
              extent=[P.t.iloc[0], P.t.iloc[-1], len(rows), 0], interpolation="nearest")
a.axvline(switch, color="#333", ls="--", lw=1)
a.text(switch + 1, 6.5, "regime\nswitch", fontsize=8.5, color="#333", va="center")
a.set_yticks(np.arange(len(rows)) + 0.5)
a.set_yticklabels([n for _, n in rows])
for lo, hi, lab, col in groups:
    a.axhline(hi, color="#999", lw=0.6)
    a.text(1.005, 1 - (lo + hi) / 2 / len(rows), lab, transform=a.transAxes,
           va="center", ha="left", fontsize=8.5, color=col)
a.set_xlabel("Time (h)")
cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.11)
cb.set_label(r"Shadow price $\theta$ (white: $\theta=0$)")
letter(a, "A", x=-0.07)

b = fig.add_subplot(gs[1, 0])
for i, (eta, col) in enumerate(zip(ETA, REP_COL), 1):
    g = T[T.replicate == i]
    lg = K / (1 + (K / X0 - 1) * np.exp(-MU * eta * (g.t - LAG)))
    b.plot(g.t, g.X_od, color=col, lw=2, label=r"dFBA, $\eta_%d=%.3f$" % (i, eta))
    b.plot(g.t, lg, color=col, lw=1.2, ls="--")
b.plot([], [], color="#555", ls="--", lw=1.2, label="Logistic proxy")
b.set_xlabel("Time (h)"); b.set_ylabel("Biomass (OD$_{600}$)")
b.legend(frameon=False, fontsize=8.5, loc="upper left")
grid(b); letter(b, "B")

c = fig.add_subplot(gs[1, 1])
for e, n, col in [("EX_lys__L_e", "Each amino acid of yeast extract", RED),
                  ("EX_glyc_e", "Glycerol and pyruvate", TEAL)]:
    y = S["C_" + e] / S["C_" + e].iloc[0]
    c.plot(S.t, y, color=col, lw=2, label=n)
c.axvline(switch, color="#333", ls="--", lw=1)
c.set_ylim(-0.03, 1.05)
c.set_xlabel("Time (h)"); c.set_ylabel("Concentration / initial")
c.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0.0, 0.08))
grid(c); letter(c, "C")
fig.savefig("fig_theta_heatmap.pdf", bbox_inches="tight")
fig.savefig("fig_theta_heatmap.png", dpi=200, bbox_inches="tight")

# ------------------------------------------------------- Model vs data
C = pd.read_csv(carbon_csv)
C = C[C.rol.str.contains("rep")]


def dnet(g):
    return (g[g.tiempo_h.between(67, 72)].OD_neto.mean()
            - g[g.tiempo_h.between(5, 8)].OD_neto.mean())


net = C.groupby(["fuente", "rol"]).apply(dnet, include_groups=False).reset_index(name="d")
net["cond"] = net.rol.str.replace(r" rep \d", "", regex=True)
order = ["YE 2%", "YE 5%", "YE 10%", "Piruvato 10 mM", "Piruvato 25 mM",
         "Piruvato 50 mM", "Glicerol 0.25%", "Glicerol 0.5%", "Glicerol 1%"]
labels = ["YE 2", "YE 5", "YE 10", "Pyr 10 mM", "Pyr 25 mM", "Pyr 50 mM",
          "Gly 0.25%", "Gly 0.5%", "Gly 1%"]
ph = pd.read_csv(f"{d_dir}/phenotypes_sole_carbon.csv")
pred = {"YE": ph[(ph.source == "Amino acids (YE)") & ph.aerobic].growth.iloc[0] > 0,
        "Piruvato": ph[(ph.source == "Pyruvate") & ph.aerobic].growth.iloc[0] > 0,
        "Glicerol": ph[(ph.source == "Glycerol") & ph.aerobic].growth.iloc[0] > 0}

L = pd.read_csv(plate_csv)
w = L.pivot_table(index="time_h", columns="well", values="od_raw").sort_index()
cond = L.drop_duplicates("well").set_index("well").condition
blank = w[[c for c in w if cond[c] == "blank"]].median(axis=1)
Pd = pd.read_csv(f"{d_dir}/dfba_plate_2_7gL.csv")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.1, 1]})
a = ax[0]
for k, (cnd, lab) in enumerate(zip(order, labels)):
    v = net[net.cond == cnd].d.values
    src = cnd.split()[0]
    col = NAVY if pred[src] else GRAY
    a.scatter(np.full(len(v), k), v, s=36, color=col, edgecolor="white", lw=1.2, zorder=3)
    a.plot([k - 0.25, k + 0.25], [np.median(v)] * 2, color="#333", lw=1.5, zorder=4)
a.axhline(0, color="#999", lw=0.8)
a.set_xticks(range(len(order))); a.set_xticklabels(labels, rotation=30, ha="right")
a.set_ylabel("Net change in OD$_{600}$, 5–8 h to 67–72 h")
a.scatter([], [], color=NAVY, s=36, label="Model: growth as sole substrate")
a.scatter([], [], color=GRAY, s=36, label="Model: no growth as sole substrate")
a.legend(frameon=False, fontsize=8.5, loc="upper right")
grid(a); letter(a, "A", x=-0.1)

b = ax[1]
for cname, col in [("2 g/L", ORANGE), ("7 g/L", NAVY)]:
    cols = [c for c in w if cond[c] == cname]
    netc = w[cols].sub(blank, axis=0)
    netc = netc[netc.index >= 5]
    netc = netc - netc[netc.index <= 8].mean()
    q = netc.quantile([0.25, 0.5, 0.75], axis=1).T
    b.fill_between(q.index, q[0.25], q[0.75], color=col, alpha=0.15, lw=0)
    b.plot(q.index, q[0.5], color=col, lw=1.6, label="Observed %s (median, IQR)" % cname)
    g = Pd[Pd.ye_gL == float(cname.split()[0])]
    b.plot(g.t, g.X_od - X0, color=col, lw=2.2, ls="--", label="dFBA %s" % cname)
b.axhline(0, color="#999", lw=0.8)
b.set_xlabel("Time (h)"); b.set_ylabel("Change in OD$_{600}$ relative to blanks")
b.legend(frameon=False, fontsize=8.2, loc="upper left", ncol=2)
grid(b); letter(b, "B", x=-0.12)
fig.tight_layout()
fig.savefig("fig_model_vs_data.pdf", bbox_inches="tight")
fig.savefig("fig_model_vs_data.png", dpi=200, bbox_inches="tight")
print("ok")
