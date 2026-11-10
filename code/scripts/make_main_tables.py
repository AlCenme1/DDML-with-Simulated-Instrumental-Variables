import pandas as pd, numpy as np, sys
S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "summary_all.csv")
EST = ["OLS", "FE-OLS", "2SLS", "DDML-SIV"]
NS = [20, 40, 80]

def fmt(x, d):
    if pd.isna(x): return "--"
    if np.isinf(x): return r"$\infty$"
    return ("%%.%df" % d) % x

def table(strength, label, caption, mcol, mlabel, dec):
    L = []
    L.append(r"\begin{table}[p]")
    L.append(r"\centering")
    L.append(r"\footnotesize")
    L.append(r"\begin{threeparttable}")
    L.append(r"\caption{%s}" % caption)
    L.append(r"\label{%s}" % label)
    L.append(r"\setlength{\tabcolsep}{2.6pt}")
    L.append(r"\begin{tabular}{l rrrr rrrr rrrr}")
    L.append(r"\toprule")
    L.append(r" & \multicolumn{4}{c}{$N=20$} & \multicolumn{4}{c}{$N=40$} & \multicolumn{4}{c}{$N=80$} \\")
    L.append(r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}")
    h = r"Bias & %s & Cov. & Length" % mlabel
    L.append(r"Estimator & %s & %s & %s \\" % (h, h, h))
    blocks = [("linear", 0.0), ("linear", 0.9), ("nonlinear", 0.0), ("nonlinear", 0.9)]
    for bi, (fs, rho) in enumerate(blocks):
        L.append(r"\midrule")
        L.append(r"\multicolumn{13}{l}{\textit{%s first stage, $\rho=%.1f$}} \\" % (fs.capitalize(), rho))
        sub = S[(S.first_stage == fs) & (S.strength == strength) & (S.rho == rho)]
        for e in EST:
            cells = []
            for N in NS:
                r = sub[(sub.N == N) & (sub.estimator == e)].iloc[0]
                cells += [fmt(r.median_bias, dec["bias"]), fmt(r[mcol], dec["m"]),
                          fmt(r.cov_wald, 3), fmt(r.len_wald_med, dec["len"])]
            L.append(r"%s & %s \\" % (e, " & ".join(cells)))
        cells = []
        for N in NS:
            r = sub[(sub.N == N) & (sub.estimator == "DDML-SIV")].iloc[0]
            cells += ["", "", fmt(r.cov_ar, 3), fmt(r.len_ar_med, dec["len"])]
        L.append(r"\quad Anderson--Rubin & %s \\" % " & ".join(cells))
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    return L

note_common = (r"Bias: median bias; Cov.: empirical coverage of the nominal 95\% interval "
               r"(Wald for the four estimators); Length: median interval length. "
               r"The row \emph{Anderson--Rubin} reports the coverage and median length of the "
               r"set of Proposition~\ref{prop:AR} built on the DDML-SIV score. "
               r"$R=500$ replications per cell; the Monte Carlo standard error of a coverage "
               r"near $0.95$ is about $0.01$. Mean bias, RMSE and MAD for every cell are "
               r"reported in Table~\ref{tab:S1} (Appendix~\ref{app:full}).")

# --- fuertes ---
L = table("strong", "tab:strong",
    r"Monte Carlo results under strong simulated instruments ($s_n=1$), by first-stage "
    r"specification, endogeneity level $\rho$ and number of cultures $N$ ($T=50$, "
    r"$\sigma_H=0.5$, $\sigma_a=0.1$).",
    "rmse", "RMSE", {"bias": 3, "m": 3, "len": 3})
L += [r"\begin{tablenotes}[flushleft]\footnotesize",
      r"  \item \emph{Note:} " + note_common.replace("Mean bias, RMSE and MAD", "Mean bias and MAD"),
      r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
open("table_strong.tex", "w").write("\n".join(L) + "\n")

# --- debiles ---
L = table("weak", "tab:weak",
    r"Monte Carlo results under weak simulated instruments ($s_n=n^{-1/2}$), by first-stage "
    r"specification, endogeneity level $\rho$ and number of cultures $N$ ($T=50$, "
    r"$\sigma_H=0.5$, $\sigma_a=0.1$).",
    "mad", "MAD", {"bias": 2, "m": 2, "len": 1})
L += [r"\begin{tablenotes}[flushleft]\footnotesize",
      r"  \item \emph{Note:} MAD: median absolute error, used instead of RMSE because an "
      r"exactly identified estimator has no finite moments \citep{Kinal1980} and the RMSE of "
      r"DDML-SIV is dominated by a few extreme replications. " + note_common.replace(
          "Mean bias, RMSE and MAD", "Mean bias and RMSE") +
      r" Under weak instruments the Anderson--Rubin set is unbounded in $97$--$99\%$ of "
      r"replications, so its median length is infinite.",
      r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
open("table_weak.tex", "w").write("\n".join(L) + "\n")
print(open("table_strong.tex").read()[:1500])
