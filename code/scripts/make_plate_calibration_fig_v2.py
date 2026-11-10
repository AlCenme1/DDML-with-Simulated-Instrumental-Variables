"""Figura de la placa de calibracion (16-23 oct, damero 2 y 7 g/L).

Uso: python3 scripts/make_plate_calibration_fig_v2.py placa_YE_16-23oct_formato_largo.csv
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

L = pd.read_csv(sys.argv[1])
fams = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({"font.family": "Inter" if "Inter" in fams else "DejaVu Sans",
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8f98", "axes.labelcolor": "#333",
                     "xtick.color": "#555", "ytick.color": "#555", "pdf.fonttype": 42})
NAVY, ORANGE, GRAY = "#1f4e79", "#c46a1b", "#8a8f98"
COL = {"2 g/L": ORANGE, "7 g/L": NAVY}

w = L.pivot_table(index="time_h", columns="well", values="od_raw").sort_index()
cond = L.drop_duplicates("well").set_index("well").condition
w = w[w.index >= 5]
y = np.log(w)
cult = [c for c in y if cond[c] != "blank"]
blanks = [c for c in y if cond[c] == "blank"]
dev = y[cult].copy()
for k in COL:
    cc = [c for c in cult if cond[c] == k]
    dev[cc] = y[cc].sub(y[cc].median(axis=1), axis=0)
dev = dev - dev.mean()
sm = dev.rolling(9, center=True, min_periods=1).mean()


def acf(M, lags):
    """Estimador estandar de la autocorrelacion (suma de productos rezagados
    sobre la varianza total de cada pocillo), promediado entre pocillos.
    Lecturas horarias; rezagos en horas."""
    out = []
    for k in lags:
        out.append(np.mean([(M[:len(M) - k, j] * M[k:, j]).sum() / (M[:, j] ** 2).sum()
                            for j in range(M.shape[1])]))
    return np.array(out)


lags = np.arange(0, 17) * 3
acf_s, acf_r = acf(sm.values, lags), acf(dev.values, lags)

fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.9))
a = ax[0]
for k, col in COL.items():
    cc = [c for c in cult if cond[c] == k]
    for c in cc:
        a.plot(y.index, y[c], color=col, lw=0.5, alpha=0.25)
    a.plot(y.index, y[cc].median(axis=1), color=col, lw=2.2, label=k)
for c in blanks:
    a.plot(y.index, y[c], color=GRAY, lw=0.8, alpha=0.7)
a.plot(y.index, y[blanks].median(axis=1), color="#444", lw=1.8, ls="--", label="Blanks")
a.set_xlabel("Time (h)"); a.set_ylabel("log OD$_{600}$ (raw)")
a.legend(frameon=False, loc="upper left", fontsize=9)
a = ax[1]
for c in cult:
    a.plot(sm.index, sm[c], color=COL[cond[c]], lw=0.7, alpha=0.5)
a.axhline(0, color="#999", lw=0.8)
a.set_xlabel("Time (h)"); a.set_ylabel("Well-specific deviation (log OD)")
a = ax[2]
a.plot(lags, acf_s, "o-", color=NAVY, ms=4, lw=1.8, label="Plate, smoothed")
a.plot(lags, acf_r, "s--", color=NAVY, ms=3.5, lw=1.2, alpha=0.6, label="Plate, unsmoothed")
a.plot(lags, 0.7 ** (lags / 3), "^-", color=ORANGE, ms=4, lw=1.8, label="AR(1), $\\phi=0.7$")
a.axhline(0, color="#999", lw=0.8)
a.set_xlabel("Lag (h)"); a.set_ylabel("Autocorrelation")
a.legend(frameon=False, loc="upper right", fontsize=9)
for x in ax:
    x.grid(axis="y", color="#e6e6e6", lw=0.8); x.set_axisbelow(True)
for x, l in zip(ax, "ABC"):
    x.text(-0.2, 1.04, "(%s)" % l, transform=x.transAxes, fontweight="bold", fontsize=12, va="bottom")
fig.tight_layout()
fig.savefig("fig_plate_calibration.pdf"); fig.savefig("fig_plate_calibration.png", dpi=200)
print("SD dev %.3f; acf smoothed 3/15/30/48 h:" % sm.values.std(), acf_s[[1, 5, 10, 16]].round(2),
      "unsmoothed:", acf_r[[1, 5, 10, 16]].round(2))
