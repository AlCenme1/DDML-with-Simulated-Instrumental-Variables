import pandas as pd, numpy as np
S=pd.read_csv("summary_all.csv")
def f(x,d=3):
    if pd.isna(x): return "--"
    if np.isinf(x): return r"$\infty$"
    if abs(x)>=1000: return "%.0f"%x
    if abs(x)>=100: return "%.1f"%x
    return ("%%.%df"%d)%x
lines=[r"% Supplementary Table S1 -- requires \usepackage{longtable,booktabs}",
r"\begin{longtable}{llrrrrrrrrr}",
r"\caption{Full Monte Carlo results ($R=500$ replications per cell, $T=50$, $\sigma_H=0.5$, $\sigma_a=0.1$). Coverage and length refer to nominal 95\% intervals; AR = Anderson--Rubin set of Proposition~\ref{prop:AR}; Unb.\ = share of unbounded AR sets; $F_X$, $F_R$ = median partial first-stage $F$ of the growth-shifting and regime instruments.}\label{tab:S1}\\",
r"\toprule",
r"$N$ & Estimator & Mean bias & Med.\ bias & RMSE & MAD & Cov.\ & Med.\ length & Cov.\ AR & Unb. & $F_X$ / $F_R$ \\",
r"\midrule\endfirsthead",
r"\toprule",
r"$N$ & Estimator & Mean bias & Med.\ bias & RMSE & MAD & Cov.\ & Med.\ length & Cov.\ AR & Unb. & $F_X$ / $F_R$ \\",
r"\midrule\endhead",
r"\bottomrule\endfoot"]
for fs in ["nonlinear","linear"]:
  for st in ["strong","weak"]:
    for rho in [0.0,0.9]:
      lines.append(r"\multicolumn{11}{l}{\textit{%s first stage, %s instruments, $\rho=%.1f$}}\\"%(fs.capitalize(),st,rho))
      sub=S[(S.first_stage==fs)&(S.strength==st)&(S.rho==rho)]
      for N in [20,40,80]:
        for e in ["OLS","FE-OLS","2SLS","DDML-SIV"]:
          r=sub[(sub.N==N)&(sub.estimator==e)].iloc[0]
          ar = (f(r.cov_ar),f(r.ar_unbounded,2),"%.1f / %.1f"%(r.F_X,r.F_R)) if e=="DDML-SIV" else ("","","")
          lines.append("%s & %s & %s & %s & %s & %s & %s & %s & %s & %s & %s \\\\"%(
            N if e=="OLS" else "", e, f(r.mean_bias), f(r.median_bias), f(r.rmse), f(r.mad),
            f(r.cov_wald), f(r.len_wald_med), *ar))
      lines.append(r"\midrule")
lines[-1]=lines[-1]  # keep
lines.append(r"\end{longtable}")
open("supp_table_S1.tex","w").write("\n".join(lines)+"\n")
print("filas:",len(lines))
