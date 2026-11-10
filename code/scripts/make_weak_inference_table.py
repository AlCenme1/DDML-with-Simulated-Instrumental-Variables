import pandas as pd, numpy as np, sys
S = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "summary_all.csv")
W = S[S.strength == "weak"]
L = [r"\begin{table}[t!]", r"\centering", r"\footnotesize", r"\begin{threeparttable}",
 r"\caption{Inference under weak simulated instruments ($s_n=n^{-1/2}$): strength of "
 r"the growth-shifting instrument and coverage of nominal 95\% intervals for $\beta_1$, "
 r"by first-stage specification, endogeneity level $\rho$ and number of cultures $N$ "
 r"($T=50$, $\sigma_H=0.5$, $\sigma_a=0.1$, $R=500$).}",
 r"\label{tab:weak_inf}",
 r"\setlength{\tabcolsep}{4pt}",
 r"\begin{tabular}{ll c cc c ccc}",
 r"\toprule",
 r" & & & \multicolumn{2}{c}{2SLS (Wald)} & & \multicolumn{3}{c}{DDML-SIV} \\",
 r"\cmidrule(lr){4-5}\cmidrule(lr){7-9}",
 r"First stage & $N$ & $F_X$ & Cov. & Length & & Cov.\ Wald & Cov.\ AR & AR unbounded \\"]
for fs in ["linear", "nonlinear"]:
    for rho in [0.0, 0.9]:
        L.append(r"\midrule")
        L.append(r"\multicolumn{9}{l}{\textit{%s, $\rho=%.1f$}} \\" % (fs.capitalize(), rho))
        for N in [20, 40, 80]:
            s = W[(W.first_stage == fs) & (W.rho == rho) & (W.N == N)]
            t = s[s.estimator == "2SLS"].iloc[0]; d = s[s.estimator == "DDML-SIV"].iloc[0]
            L.append(r" & %d & %.2f & %.3f & %.1f & & %.3f & %.3f & %.3f \\" % (
                N, d.F_X, t.cov_wald, t.len_wald_med, d.cov_wald, d.cov_ar, d.ar_unbounded))
L += [r"\bottomrule", r"\end{tabular}", r"\begin{tablenotes}[flushleft]\footnotesize",
 r"  \item \emph{Note:} $F_X$: median partial first-stage $F$-statistic of the "
 r"growth-shifting instrument, conditional on the regime instrument and cluster-robust "
 r"at the culture level. Cov.: empirical coverage; Length: median length of the 2SLS "
 r"Wald interval. Cov.\ AR and AR unbounded: coverage of the Anderson--Rubin set of "
 r"Proposition~\ref{prop:AR} and share of replications in which it is unbounded. The "
 r"Monte Carlo standard error of a coverage near $0.95$ is about $0.01$. Point-estimation "
 r"results for these scenarios are in Table~\ref{tab:weak} (Appendix~\ref{app:full}).",
 r"\end{tablenotes}", r"\end{threeparttable}", r"\end{table}"]
open("table_weak_inference.tex", "w").write("\n".join(L) + "\n")
print("\n".join(L[12:20]))
