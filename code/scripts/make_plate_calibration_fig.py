"""Figura de calibracion de la placa piloto (30 pocillos, OD cruda)."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

plate = sys.argv[1] if len(sys.argv) > 1 else "placa_YE_08-14oct_formato_largo.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "fig_plate_calibration"
fams = {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({"font.family": "Inter" if "Inter" in fams else "DejaVu Sans",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8f98", "axes.labelcolor": "#333",
    "xtick.color": "#555", "ytick.color": "#555", "pdf.fonttype": 42})
NAVY, GRAY, ORANGE = "#1f4e79", "#8a8f98", "#c46a1b"

L = pd.read_csv(plate)
w = L.pivot_table(index="time_h", columns="well", values="od_raw").sort_index()
w = w[w.index >= 5]
y = np.log(w)
common = y.median(axis=1)
r = y.sub(common, axis=0); r = r - r.mean()
drift = r.rolling(9, center=True, min_periods=1).mean()

def acf(M, lags):
    out = []
    for k in lags:
        a, b = M[:-k] if k else M, M[k:]
        out.append(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(M.shape[1])]))
    return np.array(out)
lags = np.arange(0, 17)            # en pasos de 3 h
D3, R3 = drift.values[::3], r.values[::3]
acf_d, acf_r = acf(D3, lags), acf(R3, lags)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
a = ax[0]
for c in y: a.plot(y.index, y[c], color=GRAY, lw=0.6, alpha=0.5)
a.plot(common.index, common, color=NAVY, lw=2.2, label="Plate median")
a.set_xlabel("Time (h)"); a.set_ylabel("log OD$_{600}$ (raw)")
a.legend(frameon=False, loc="upper left")
a = ax[1]
for c in drift: a.plot(drift.index, drift[c], color=NAVY, lw=0.7, alpha=0.45)
a.axhline(0, color="#999", lw=0.8)
a.set_xlabel("Time (h)"); a.set_ylabel("Well-specific deviation (log OD)")
a = ax[2]
a.plot(lags * 3, acf_d, "o-", color=NAVY, ms=4, lw=1.8, label="Plate, smoothed drift")
a.plot(lags * 3, acf_r, "s--", color=NAVY, ms=3.5, lw=1.2, alpha=0.6, label="Plate, unsmoothed")
a.plot(lags * 3, 0.7 ** lags, "^-", color=ORANGE, ms=4, lw=1.8, label="AR(1), $\\phi=0.7$")
a.set_ylim(-0.05, 1.05); a.set_xlabel("Lag (h)"); a.set_ylabel("Autocorrelation")
a.legend(frameon=False, loc="upper right", fontsize=9)
for x in ax: x.grid(axis="y", color="#e6e6e6", lw=0.8); x.set_axisbelow(True)
for x, l in zip(ax, "ABC"):
    x.text(-0.2, 1.04, "(%s)" % l, transform=x.transAxes, fontweight="bold", fontsize=12, va="bottom")
fig.tight_layout()
fig.savefig(out + ".pdf"); fig.savefig(out + ".png", dpi=200)
print("acf drift lag 3h,15h,30h,48h:", acf_d[[1, 5, 10, 16]].round(3))
print("acf raw   lag 3h,15h,30h,48h:", acf_r[[1, 5, 10, 16]].round(3))
