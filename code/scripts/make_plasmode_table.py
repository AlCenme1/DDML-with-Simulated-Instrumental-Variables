"""Tabla LaTeX de la evaluacion calibrada (plasmode) a partir de los CSV.

Uso: python3 scripts/make_plasmode_table.py plasmode_runs > tab_plasmode.tex
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

BETA1 = 1.0
d = sys.argv[1] if len(sys.argv) > 1 else "plasmode_runs"
pat = re.compile(r"pm_(empirical|ar1)_n(\d+)_rho([\d.]+)_(strong|weak)\.csv")


def summ(df):
    df = df.drop_duplicates(subset=["rep", "estimator"])
    out = {}
    for est, g in df.groupby("estimator"):
        err = g["beta1"] - BETA1
        r = dict(R=g["rep"].nunique(), bias=err.median(), mad=err.abs().median(),
                 cov=g["cov_wald"].mean(), len=g["len_wald"].median())
        if est == "DDML-SIV":
            r.update(cov_ar=g["cov_ar"].mean(), unb=np.isinf(g["len_ar"]).mean(),
                     len_ar=g["len_ar"].median(), FX=g["firstF"].median())
        out[est] = r
    return out


rows = []
for f in sorted(glob.glob(os.path.join(d, "pm_*.csv"))):
    m = pat.search(os.path.basename(f))
    if not m:
        continue
    drift, n, rho, st = m.group(1), int(m.group(2)), float(m.group(3)), m.group(4)
    rows.append((drift, n, rho, st, summ(pd.read_csv(f))))

order = {("empirical", 0.9, "strong"): 0, ("ar1", 0.9, "strong"): 1,
         ("empirical", 0.0, "strong"): 2, ("empirical", 0.9, "weak"): 3}
rows.sort(key=lambda r: (order.get((r[0], r[2], r[3]), 9), r[1]))
label = {0: "Empirical drift, $\\rho=0.9$, strong",
         1: "AR(1) drift, $\\rho=0.9$, strong",
         2: "Empirical drift, $\\rho=0$, strong",
         3: "Empirical drift, $\\rho=0.9$, weak ($s_n=n^{-1/2}$)"}


def fmt(x, k=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if np.isinf(x):
        return "$\\infty$"
    out = ("%." + str(k) + "f") % x
    return out[1:] if out.startswith("-") and float(out) == 0 else out


print("\\begin{table}[!t]\n\\centering\n\\footnotesize")
print("\\caption{Calibrated evaluation: performance for $\\beta_1$ by drift of "
      "the latent state, endogeneity, instrument strength and number of "
      "cultures $N$ (assignment by culture, $T=50$ readings every 3~h).}")
print("\\label{tab:plasmode}\n\\setlength{\\tabcolsep}{3pt}")
print("\\begin{tabular}{r c cc cc cc ccc}\n\\toprule")
print(" & & \\multicolumn{2}{c}{OLS} & \\multicolumn{2}{c}{FE-OLS} & "
      "\\multicolumn{2}{c}{2SLS} & \\multicolumn{3}{c}{DDML-SIV} \\\\")
print("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-11}")
print("$N$ & $F_X$ & Bias & Cov. & Bias & Cov. & MAD & Cov. & MAD & Cov.\\ Wald "
      "& Cov.\\ AR (unb.) \\\\\n\\midrule")
cur = None
for drift, n, rho, st, s in rows:
    g = order.get((drift, rho, st), 9)
    if g != cur:
        if cur is not None:
            print("\\midrule")
        print("\\multicolumn{11}{l}{\\textit{%s}} \\\\" % label.get(g, drift))
        cur = g
    o, fe, iv, dd = s["OLS"], s["FE-OLS"], s["2SLS"], s["DDML-SIV"]
    print("%d & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s (%s) \\\\" % (
        n, fmt(dd["FX"], 1), fmt(o["bias"]), fmt(o["cov"]), fmt(fe["bias"]),
        fmt(fe["cov"]), fmt(iv["mad"]), fmt(iv["cov"]), fmt(dd["mad"]),
        fmt(dd["cov"]), fmt(dd["cov_ar"]), fmt(dd["unb"])))
print("\\bottomrule\n\\end{tabular}")
reps = {}
for _, n, _, _, s in rows:
    reps.setdefault(s["OLS"]["R"], set()).add(n)
print("\\begin{tablenotes}\n  \\item \\emph{Note:} Bias: median bias; MAD: median "
      "absolute error; Cov.: empirical coverage of the nominal 95\\%% interval "
      "(Wald, clustered by culture); Cov.\\ AR: coverage of the Anderson--Rubin "
      "set of Proposition~\\ref{prop:AR}, with the share of replications in "
      "which it is unbounded in parentheses. $F_X$: median partial first-stage "
      "statistic of the growth-shifting instrument. Replications per cell: %s."
      % "; ".join("%d for $N=%s$" % (r, ",".join(str(x) for x in sorted(ns)))
                  for r, ns in sorted(reps.items(), reverse=True)))
print("\\end{tablenotes}\n\\end{table}")
