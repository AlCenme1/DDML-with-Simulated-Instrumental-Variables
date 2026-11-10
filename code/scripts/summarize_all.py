import pandas as pd, numpy as np, os
import sys
UP = sys.argv[1] if len(sys.argv) > 1 else "resultados"   # carpeta con los CSV
rows=[]; theta=[]
for fs in ["linear","nonlinear"]:
  for st in ["strong","weak"]:
    for N in [20,40,80]:
      for r,rtag in [(0.0,"0_0"),(0.9,"0_9")]:
        base="%s/%s_%s_N%d_rho"%(UP,fs,st,N)
        cands=[base+rtag+".csv", base+rtag.replace("_",".")+".csv"]   # rho0_0 o rho0.0
        f=next((c for c in cands if os.path.exists(c)), None)
        if f is None:
            raise SystemExit("No encuentro el archivo: %s (busque %s)" % (os.path.basename(cands[1]), " o ".join(cands)))
        df=pd.read_csv(f).drop_duplicates(subset=["rep","estimator"])
        assert df.rep.nunique()>=500 and "firstF_R" in df.columns, f
        for est,g in df.groupby("estimator",sort=False):
            e=g.beta1-1
            row=dict(first_stage=fs,strength=st,N=N,rho=r,estimator=est,reps=g.rep.nunique(),
                     mean_bias=e.mean(),median_bias=e.median(),rmse=np.sqrt((e**2).mean()),
                     mad=np.median(np.abs(e)),cov_wald=g.cov_wald.mean(),len_wald_med=g.len_wald.median())
            if est=="DDML-SIV":
                row.update(cov_ar=g.cov_ar.mean(),len_ar_med=g.len_ar.median(),
                           ar_unbounded=np.isinf(g.len_ar).mean(),
                           F_X=g.firstF.median(),F_R=g.firstF_R.median())
                if r==0.0:
                    theta.append(dict(first_stage=fs,strength=st,N=N,hidden=int(g.hidden.iloc[0]),
                        theta_norm=g.theta_norm.mean(),theta_norm_sd=g.theta_norm.std(),
                        active_frac=g.active_frac.mean(),ups=g.ups_mean.mean(),used_net=g.used_net.mean()))
            rows.append(row)
S=pd.DataFrame(rows); S.to_csv("summary_all.csv",index=False)
T=pd.DataFrame(theta); T.to_csv("theta_diag.csv",index=False)
pd.set_option("display.width",260); pd.set_option("display.max_rows",200)
print(S.round(3).to_string(index=False)); print(); print(T.round(3).to_string(index=False))
