import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

mpl.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","DejaVu Serif"],
    "font.size":10,"axes.titlesize":10.5,"axes.labelsize":9.5,"xtick.labelsize":8.5,"ytick.labelsize":8.5,
    "legend.fontsize":9,"axes.linewidth":0.8,"lines.linewidth":1.4,"lines.markersize":5.5,
    "pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":300})

S=pd.read_csv("summary_all.csv")
EST=["OLS","FE-OLS","2SLS","DDML-SIV"]
COL={"OLS":"#4C72B0","FE-OLS":"#8172B3","2SLS":"#DD8452","DDML-SIV":"#55A868"}
MK={"OLS":"o","FE-OLS":"D","2SLS":"s","DDML-SIV":"^"}
NS=[20,40,80]

def fig(fs,st,fname):
    sub=S[(S.first_stage==fs)&(S.strength==st)]
    f,ax=plt.subplots(2,4,figsize=(9.6,4.6),sharex=True)
    for i,rho in enumerate([0.0,0.9]):
        s=sub[sub.rho==rho]
        panels=[("median_bias","Median bias",0.0),("mad","Median absolute error",None),
                ("cov_wald","Coverage (95%)",0.95),("len_wald_med","Median CI length",None)]
        for j,(col,title,ref) in enumerate(panels):
            a=ax[i,j]
            for e in EST:
                g=s[s.estimator==e].sort_values("N")
                a.plot(g.N,g[col],marker=MK[e],color=COL[e],markerfacecolor="white",markeredgewidth=1.2,zorder=3)
            d=s[s.estimator=="DDML-SIV"].sort_values("N")
            if col=="cov_wald":
                a.plot(d.N,d.cov_ar,ls="--",marker="^",color=COL["DDML-SIV"],markerfacecolor=COL["DDML-SIV"],zorder=4)
                a.set_ylim(-0.03,1.03)
            if col=="len_wald_med":
                fin=np.isfinite(d.len_ar_med)
                if fin.any():
                    a.plot(d.N[fin],d.len_ar_med[fin],ls="--",marker="^",color=COL["DDML-SIV"],markerfacecolor=COL["DDML-SIV"],zorder=4)
                a.set_yscale("log")
            if col=="mad" and st=="weak": a.set_yscale("log")
            if ref is not None: a.axhline(ref,color="grey",lw=0.7,ls=":",zorder=1)
            a.set_xscale("log"); a.set_xticks(NS); a.set_xticklabels([str(x) for x in NS])
            a.minorticks_off() if False else None
            a.grid(True,axis="y",lw=0.4,alpha=0.35); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
            if i==0: a.set_title(title,pad=6)
            if j==0: a.set_ylabel(r"$\rho=%.1f$"%rho+"\n")
            if i==1: a.set_xlabel(r"Number of cultures $N$")
    h=[Line2D([0],[0],color=COL[e],marker=MK[e],markerfacecolor="white",label=e) for e in EST]
    h.append(Line2D([0],[0],color=COL["DDML-SIV"],ls="--",marker="^",label="DDML-SIV (Anderson-Rubin)"))
    f.legend(handles=h,loc="lower center",ncol=5,frameon=False,bbox_to_anchor=(0.5,-0.01))
    f.tight_layout(rect=[0,0.05,1,1])
    from matplotlib.ticker import NullLocator, FuncFormatter, LogLocator
    fmt=FuncFormatter(lambda v,p: ("%g" % v))
    for x in ax.flat:
        x.xaxis.set_minor_locator(NullLocator())
        if x.get_yscale()=="log":
            x.yaxis.set_major_locator(LogLocator(base=10,subs=(1.0,2.0,5.0)))
            x.yaxis.set_major_formatter(fmt)
            x.yaxis.set_minor_locator(NullLocator())
    f.savefig(fname+".pdf",bbox_inches="tight"); f.savefig(fname+".png",bbox_inches="tight",dpi=200)
    plt.close(f)

for fs,st in [("nonlinear","strong"),("linear","strong"),("nonlinear","weak"),("linear","weak")]:
    fig(fs,st,"fig_%s_%s"%(fs,st))
print("ok")
