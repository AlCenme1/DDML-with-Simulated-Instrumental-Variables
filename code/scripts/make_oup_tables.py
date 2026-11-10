"""Genera, en formato de la clase OUP, todas las tablas de simulacion
del manuscrito a partir de los CSV (sin transcripcion manual)."""
import re, sys, os
import numpy as np, pandas as pd
B = sys.argv[1]; UP = sys.argv[2]

def to_oup(tex, wide=True):
    tex = tex.replace(r"\begin{threeparttable}", "").replace(r"\end{threeparttable}", "")
    tex = tex.replace(r"\begin{tablenotes}[flushleft]\footnotesize", r"\begin{tablenotes}")
    tex = tex.replace(r"\bottomrule", r"\botrule")
    tex = re.sub(r"\\begin\{table\}\[[^\]]*\]", r"\\begin{table*}[!t]" if wide else r"\\begin{table}[!t]", tex)
    if wide: tex = tex.replace(r"\end{table}", r"\end{table*}")
    tex = tex.replace(r"Table~\ref{tab:S1} (Appendix~\ref{app:full})", "Table~S1 of the Supplementary Material")
    return re.sub(r"\n\s*\n+", "\n", tex).strip() + "\n"

out = {}
out["tab:strong"]   = to_oup(open(f"{B}/table_strong.tex").read())
out["tab:weak_inf"] = to_oup(open(f"{B}/table_weak_inference.tex").read())
out["tab:weak"]     = to_oup(open(f"{B}/table_weak.tex").read())

# ---- Tabla de penalizacion (tab:8) desde los CSV ----
lab = {"none": "No regularization", "uniform": r"Uniform Ridge (fixed $\lambda$)",
       "adaptive": r"Adaptive Ridge ($\gamma_j/\Gamma_j$)"}
rows = []
for rho, rt in [(0.0, "0_0"), (0.9, "0_9")]:
    rows.append(r"\multicolumn{7}{l}{$\rho=%.1f$} \\" % rho); rows.append(r"\midrule")
    for pen in ["none", "uniform", "adaptive"]:
        d = pd.read_csv(f"{UP}/penalty_{pen}_nonlinear_weak_N40_rho{rt}.csv").drop_duplicates(subset=["rep", "estimator"])
        g = d[d.estimator == "DDML-SIV"]; e = g.beta1 - 1
        rows.append(r"%s & %.2f & %.1f & %.1f & %.3f & %.3f & %.2f \\" % (
            lab[pen], e.median(), np.sqrt((e ** 2).mean()), np.median(np.abs(e)),
            g.cov_wald.mean(), g.cov_ar.mean(), g.used_net.mean()))
    if rho == 0.0: rows.append(r"\midrule")
out["tab:8"] = "\n".join([r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
 r"\caption{Effect of first-stage penalization on DDML-SIV under a nonlinear first stage with weak simulated instruments, $N=40$, $R=500$ replications: median bias, RMSE, median absolute error (MAD), coverage of nominal 95\% Wald and Anderson--Rubin intervals, and share of cross-fitting folds in which the network, rather than the linear fallback, was selected.}",
 r"\label{tab:8}", r"\begin{tabular}{lcccccc}", r"\toprule",
 r"\textbf{First-stage penalty} & \textbf{Med.\ bias} & \textbf{RMSE} & \textbf{MAD} & \textbf{Cov.\ Wald} & \textbf{Cov.\ AR} & \textbf{Network} \\",
 r"\midrule"] + rows + [r"\botrule", r"\end{tabular}", r"\begin{tablenotes}",
 r"  \item \emph{Note:} RMSE is dominated by a few extreme replications, as expected for an exactly identified estimator without finite moments; MAD is the more reliable comparison. The adaptive-penalty rows coincide replication by replication with the corresponding cells of Table~\ref{tab:weak}.",
 r"\end{tablenotes}", r"\end{table*}"]) + "\n"

# ---- Tabla de diagnosticos de theta desde theta_diag.csv ----
T = pd.read_csv(f"{B}/theta_diag.csv")
def r(fs, st, col, fmt):
    return [fmt % T[(T.first_stage == fs) & (T.strength == st) & (T.N == N)][col].iloc[0] for N in (20, 40, 80)]
body = []
for fs, name in [("linear", "Linear"), ("nonlinear", "Nonlinear")]:
    body.append(r"\multirow{5}{*}{%s}" % name)
    for col, lab_, fmt in [("theta_norm", r"Mean $\|\hat{\boldsymbol\theta}\|$", "%.2f"),
                           ("theta_norm_sd", r"SD of $\|\hat{\boldsymbol\theta}\|$", "%.2f"),
                           ("active_frac", r"Mean active fraction$^{a}$", "%.2f"),
                           ("ups", r"Mean adaptive Ridge weight$^{b}$", "%.1f"),
                           ("used_net", r"Share of folds using the network", "%.2f")]:
        s = r(fs, "strong", col, fmt); w = r(fs, "weak", col, fmt)
        body.append(r"  & %s & %s & & %s \\" % (lab_, " & ".join(s), " & ".join(w)))
    if fs == "linear": body.append(r"\midrule")
out["tab:theta_diag"] = "\n".join([r"\begin{table*}[!t]", r"\centering", r"\footnotesize",
 r"\caption{Diagnostics of the fitted first-stage network parameters $\hat{\boldsymbol{\theta}}$ (Eq.~\eqref{eq:ERM}), averaged over cross-fitting folds that selected the network and over $R=500$ Monte Carlo replications. Network width $M=14$, $19$ and $25$ for $N=20$, $40$ and $80$.}",
 r"\label{tab:theta_diag}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{ll ccc c ccc}", r"\toprule",
 r"& & \multicolumn{3}{c}{Strong ($s_n=1$)} & & \multicolumn{3}{c}{Weak ($s_n=n^{-1/2}$)} \\",
 r"\cmidrule(lr){3-5}\cmidrule(lr){7-9}",
 r"Stage & Diagnostic & $N=20$ & $N=40$ & $N=80$ & & $N=20$ & $N=40$ & $N=80$ \\", r"\midrule"] + body + [
 r"\botrule", r"\end{tabular}", r"\begin{tablenotes}",
 r"  \item[$^{a}$] Share of network parameters with $|\hat\theta_j|>10^{-3}$.",
 r"  \item[$^{b}$] Mean over parameters of the penalty weight $(\lambda_n/n_k)\,\gamma_j/\Gamma_j$, truncated at 50; larger values indicate stronger shrinkage.",
 r"  \item \emph{Note:} The diagnostics do not depend on the endogeneity magnitude $\rho$, since the first stage regresses $X_{it}$ on $\mathbf{H}^{*}_{it}$ only and never uses $Y_{it}$; the values shown are those of the $\rho=0$ runs, which share random seeds with the $\rho=0.9$ runs.",
 r"\end{tablenotes}", r"\end{table*}"]) + "\n"

for k, v in out.items():
    open(f"{B}/oup_{k.replace(':', '_')}.tex", "w").write(v)
print("ok", list(out))
