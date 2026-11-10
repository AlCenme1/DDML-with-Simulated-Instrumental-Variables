"""Tabla fusionada (instrumentos debiles + DDML-F). Uso desde la raiz del repo:
   python code/scripts/make_weak_merged_table.py > manuscript/tab_weak_merged.tex
DDML-F se toma de results/extra_estimators (reps 0-99) y, si existe, de
results/extra_estimators_400 (semillas 100-499, reps desplazadas +100)."""
import glob, os, sys
import numpy as np, pandas as pd
S = pd.read_csv("results/monte_carlo/summary_all.csv")
def ddmlf(fs, st, rho):
    r = str(rho).replace(".", "_")
    parts = []
    a = "results/extra_estimators/%s_%s_N40_rho%s.csv" % (fs, st, r)
    if os.path.exists(a): parts.append(pd.read_csv(a))
    b = "results/extra_estimators_400/%s_%s_N40_rho%s.csv" % (fs, st, r)
    if os.path.exists(b):
        x = pd.read_csv(b); x["rep"] += 100; parts.append(x)
    d = pd.concat(parts); d = d[d.estimator == "DDML-F5"].drop_duplicates("rep")
    e = d.beta1 - 1
    return dict(n=len(d), bias=e.median(), mad=e.abs().median(),
                cov=d.cov_wald.mean(), length=d.len_wald.median())
def fl(x): return ("%.1f" % x) if x >= 10 else ("%.2f" % x)
def cell(row):
    return "%.2f & %.2f & %.3f & %s" % (row.median_bias, row.mad, row.cov_wald, fl(row.len_wald_med))
def block(st, fs, rho, ests, with_ar):
    out = []
    lab = "%s first stage, $\\rho=%s$" % (fs.capitalize(), rho)
    out.append("\\multicolumn{13}{l}{\\textit{%s}} \\\\" % lab)
    for e in ests:
        cells = []
        for N in (20, 40, 80):
            r = S[(S.strength == st) & (S.first_stage == fs) & (S.rho == float(rho)) & (S.N == N) & (S.estimator == e)].iloc[0]
            cells.append(cell(r))
        out.append("%s & %s \\\\" % (e, " & ".join(cells)))
    f = ddmlf(fs, st, rho)
    fc = "%.2f & %.2f & %.3f & %s" % (f["bias"], f["mad"], f["cov"], fl(f["length"]))
    out.append("DDML-F$^{\\dagger}$ & \\multicolumn{4}{c}{--} & %s & \\multicolumn{4}{c}{--} \\\\" % fc)
    if with_ar:
        cs = []
        for N in (20, 40, 80):
            r = S[(S.strength == st) & (S.first_stage == fs) & (S.rho == float(rho)) & (S.N == N) & (S.estimator == "DDML-SIV")].iloc[0]
            cs.append("& & & %.3f & $\\infty$" % r.cov_ar)
        out.append("\\quad Anderson--Rubin " + " ".join(cs) + " \\\\")
    return out, f["n"]
rows = []; ns = set()
rows.append("\\multicolumn{13}{l}{\\textbf{Panel A. Weak simulated instruments ($s_n=n^{-1/2}$)}} \\\\")
for fs in ("linear", "nonlinear"):
    for rho in ("0.0", "0.9"):
        b, n = block("weak", fs, rho, ["OLS", "FE-OLS", "2SLS", "DDML-SIV"], True); rows += b; ns.add(n)
rows.append("\\midrule")
rows.append("\\multicolumn{13}{l}{\\textbf{Panel B. Strong simulated instruments}} \\\\")
for fs in ("linear", "nonlinear"):
    for rho in ("0.0", "0.9"):
        b, n = block("strong", fs, rho, ["2SLS", "DDML-SIV"], False); rows += b; ns.add(n)
hdr = r"""\begin{table*}[!t]
\centering
\footnotesize
\caption{Point estimation and Wald inference under weak (Panel A) and strong (Panel B) simulated instruments, by first-stage specification, endogeneity level $\rho$ and number of cultures $N$ ($T=50$, $\sigma_H=0.5$, $\sigma_a=0.1$).}
\label{tab:weak}
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l rrrr rrrr rrrr}
\toprule
 & \multicolumn{4}{c}{$N=20$} & \multicolumn{4}{c}{$N=40$} & \multicolumn{4}{c}{$N=80$} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
Estimator & Bias & MAD & Cov. & Length & Bias & MAD & Cov. & Length & Bias & MAD & Cov. & Length \\
\midrule
"""
note = r"""\bottomrule
\end{tabular}
\begin{tablenotes}
  \item \emph{Note:} MAD: median absolute error, used instead of RMSE because an exactly identified estimator has no finite moments \citep{Kinal1980}. Bias: median bias; Cov.: empirical coverage of the nominal 95\% Wald interval; Length: median interval length. The row \emph{Anderson--Rubin} reports the coverage of the set of Proposition~\ref{prop:AR} built on the DDML-SIV score; $\infty$ indicates that the median set is unbounded. $R=500$ replications per cell, except $^{\dagger}$: DDML-F (Remark~\ref{rem:ddmlF}; three independent constructed instruments and a Fuller(1) correction) was evaluated only at $N=40$, with $R=@R@$ replications per cell (the same seeds as the other estimators).
\end{tablenotes}
\end{table*}
""".replace("@R@", "/".join(str(n) for n in sorted(ns)))
print(hdr + "\n".join(rows) + "\n" + note)
