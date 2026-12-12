"""Builds notebooks/empirical_figure.ipynb (run from the repository root).
Requires the outputs of empirical_beta1.ipynb and empirical_beta1_paired.ipynb."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Figura y tabla empíricas (Sección `sec:empirical`)

(A) Placa de calibración: OD cruda mediana por concentración y de los blancos. (B) Diferencia 7 − 2 g/L en la tasa
log horaria por tramo, observada y predicha. (C) Placa pareada: cambio de OD neta (inoculado − control) desde 21.6 h,
mediana por nivel, observado y predicho por \gsmm{}. (D) Detectabilidad: probabilidad de que el conjunto AR excluya
$\beta_1=0$ cuando $\beta_1=1$, con el ruido medido en la placa pareada, según el número de cultivos y un multiplicador
$m$ de la señal predicha.

Además: tabla de diagnóstico de ambas placas, todo con residuos de muestra completa (efectos fijos de tiempo; en la
placa de calibración también fila, columna y borde).
""")

code(r"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib as mpl
import matplotlib.pyplot as plt
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
sys.path.insert(0, os.path.abspath('code'))
from empirical_tools import resid, cl_iv, cl_first_stage_F, rf_fs_cov, unbiased_iv, ar_set, fmt_ar
OUT = 'results/empirical_figure'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261212)

mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'legend.frameon': False, 'pdf.fonttype': 42})
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
C_BLUE, C_ORANGE, C_GRAY = '#257de0', '#f47230', '#8a8a8a'
RAMP = ['#84b9f3', '#519ced', '#257de0', '#1b64be', '#0f4a96']   # ordinal, step 250 -> 650
RAMP4 = ['#84b9f3', '#338ced', '#1b64be', '#0e3d7e']

cal = pd.read_csv('results/empirical/empirical_panel.csv')
cal_diag = pd.read_csv('results/empirical/exclusion_diagnostic.csv')
raw_cal = pd.read_csv('data/plate/placa_YE_16-23oct_formato_largo.csv')
par = pd.read_csv('results/empirical_paired/paired_panel.csv')
raw_par = pd.read_csv('data/plate/placa_YE_mapa_corregido_largo.csv')
""")

md("## Estadísticos de ambas placas (residuos de muestra completa)")

code(r"""
def plate_stats(d, cluster, extra):
    W = np.column_stack([np.ones(len(d)), pd.get_dummies(d.time_h.astype(str), drop_first=True, dtype=float)] + extra)
    y, x, z = (resid(d[c].values, W) for c in ['Y', 'X', 'Z'])
    g = pd.factorize(d[cluster])[0]
    N = g.max() + 1
    tc = stats.t.ppf(0.975, N - 1)
    ols = cl_iv(y, x, x, g)
    tsls = cl_iv(y, x, z, g)
    xi1, xi2, S = rf_fs_cov(y, x, z, g)
    k, v = ar_set(y, x, z, g, stats.f.ppf(0.95, 1, N - 1))
    return dict(N=N, F=cl_first_stage_F(x, z, g), rf_t=xi1 / np.sqrt(S[0, 0]),
                ols=ols[0], ols_ci=(ols[0] - tc * ols[1], ols[0] + tc * ols[1]),
                tsls=tsls[0], tsls_ci=(tsls[0] - tc * tsls[1], tsls[0] + tc * tsls[1]),
                signr=unbiased_iv(xi1, xi2, S), ar=fmt_ar(k, v, 2))

cal_extra = [pd.get_dummies(cal.row, drop_first=True, dtype=float),
             pd.get_dummies(cal.col.astype(str), drop_first=True, dtype=float), cal.edge.values]
S_cal = plate_stats(cal, 'well', cal_extra)
S_par = plate_stats(par, 'pair', [])
par_diag = pd.read_csv('results/empirical_paired/exclusion_diagnostic_paired.csv')
plac_cal = cal_diag.iloc[0]
plac_par = par_diag.iloc[0]
for name, S_ in [('calibración', S_cal), ('pareada', S_par)]:
    print(name, {k: (np.round(v, 3) if not isinstance(v, str) else v) for k, v in S_.items()})
print('placebo t: calibración %.2f, pareada %.2f' % (plac_cal.t, plac_par.t))
""")

md(r"""
## Detectabilidad con el ruido de la placa pareada

Ruido: residuos de $Y$ en la placa pareada tras efectos fijos de tiempo y la proyección sobre el instrumento (para no
arrastrar la forma reducida observada). Cada réplica remuestrea $N$ trayectorias de pares, asigna los cinco niveles de
forma balanceada y genera $Y=m\,\widehat X^{\rm cond}_{c,t}+e_{it}$ ($\beta_1=1$). Se registra si AR rechaza $\beta_1=0$
($F_{1,N-1}$, 5 %), que con un instrumento equivale a la prueba de forma reducida agrupada.
""")

code(r"""
times = np.sort(par.time_h.unique())
P = par.pivot_table(index='pair', columns='time_h', values='Y')[times]
Zlev = par.groupby(['conc', 'time_h']).Z.first().unstack()[times]
levels = Zlev.index.values
# ruido: Y residualizado en efectos fijos de tiempo y en Z
Wn = pd.get_dummies(par.time_h.astype(str), dtype=float).values
zr = resid(par.Z.values, Wn)
yr = resid(par.Y.values, Wn)
e = yr - zr * (zr @ yr) / (zr @ zr)
E = pd.Series(e, index=pd.MultiIndex.from_frame(par[['pair', 'time_h']])).unstack()[times].values
T = len(times)

def power(N, mult, R=2000):
    crit = stats.f.ppf(0.95, 1, N - 1)
    lev = np.resize(np.arange(len(levels)), N)
    hits = 0
    for _ in range(R):
        rng.shuffle(lev)
        noise = E[rng.integers(0, E.shape[0], N)]
        Z = Zlev.values[lev]
        Y = mult * Z + noise
        Zc = Z - Z.mean(0)          # efectos fijos de tiempo
        Yc = Y - Y.mean(0)
        s = (Zc * Yc).sum(1)
        ar0 = N * s.mean() ** 2 / s.var(ddof=1)
        hits += ar0 > crit
    return hits / R

NS = [15, 30, 60, 120, 240]
MULTS = [1, 2, 3, 5]
pw = pd.DataFrame({m: [power(N, m) for N in NS] for m in MULTS}, index=NS)
pw.index.name = 'N'
pw.to_csv(os.path.join(OUT, 'detectability.csv'))
size = {N: power(N, 0.0) for N in [15, 60]}
print('tamaño de la prueba con señal nula (debe ser ~0.05):', size)
print(pw.round(3))
""")

md("## Figura")

code(r"""
fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
fig.subplots_adjust(left=0.09, right=0.985, top=0.94, bottom=0.09, wspace=0.28, hspace=0.42)
for ax in axs.flat:
    ax.yaxis.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelcolor=INK)

# (A) placa de calibración, OD cruda mediana
ax = axs[0, 0]
r = raw_cal[raw_cal.time_h >= 5]
med = r.groupby(['condition', 'time_h']).od_raw.median().unstack(0)
ax.axvspan(21.1, 60, color='#f2f2f2', lw=0)
for cond, col, lab in [('blank', C_GRAY, 'Blanks (one medium)'), ('2 g/L', C_BLUE, '2 g L$^{-1}$'), ('7 g/L', C_ORANGE, '7 g L$^{-1}$')]:
    ax.plot(med.index, med[cond], color=col, lw=1.6, solid_capstyle='round', label=lab)
ax.set_xlabel('Time (h)')
ax.set_ylabel('Median raw OD$_{600}$')
ax.set_xlim(0, 170)
ax.legend(loc='upper left', bbox_to_anchor=(0.30, 1.02), fontsize=7, handlelength=1.4)
ax.text(40.5, ax.get_ylim()[1], '21–60 h', ha='center', va='top', color=INK2, fontsize=6.5)

# (B) diferencia 7 - 2 por tramo, observada y predicha
ax = axs[0, 1]
xs = np.arange(len(cal_diag))
ax.axhline(0, color=INK2, lw=0.6)
ax.errorbar(xs - 0.12, cal_diag.obs * 1e3, yerr=1.96 * cal_diag.se * 1e3, fmt='o', ms=4.5, color=C_BLUE,
            ecolor=C_BLUE, elinewidth=1.2, capsize=0, label='Observed (95% CI)')
ax.plot(xs + 0.12, cal_diag.pred * 1e3, 'D', ms=4.5, mfc='white', mec=INK, mew=1.0, label='Predicted by iSRU780')
ax.set_xticks(xs)
ax.set_xticklabels([t.replace('-', '–') for t in cal_diag.tramo])
ax.set_xlabel('Window')
ax.set_ylabel('7 − 2 g L$^{-1}$ difference in\nlog-OD rate (10$^{-3}$ h$^{-1}$)')
ax.legend(loc='lower right', fontsize=7, handlelength=1.2)

# (C) placa pareada: cambio de OD neta desde el inicio de la ventana
ax = axs[1, 0]
rp = raw_par.copy()
piv = rp.pivot_table(index='time_h', columns='well', values='od_raw')
t0 = par.time_h.min()
tt = piv.index[(piv.index >= t0 - 1e-9) & (piv.index <= 156)]
pairs = rp.drop_duplicates('pair_id')
for i, c in enumerate(levels):
    nets = []
    for pid in rp[rp.ye_pct == c].pair_id.unique():
        sub = rp[rp.pair_id == pid].drop_duplicates('well')
        wi = sub[sub.role == 'inoculated'].well.iloc[0]
        wb = sub[sub.role != 'inoculated'].well.iloc[0]
        n = (piv.loc[tt, wi] - piv.loc[tt, wb]).values
        nets.append(n - n[0])
    smooth = pd.Series(np.median(nets, axis=0), index=tt).rolling(9, center=True, min_periods=3).median()
    ax.plot(tt, smooth.values, color=RAMP[i], lw=1.5, label='%g g L$^{-1}$' % c)
    zt = par[par.conc == c].groupby('time_h').Z.first()
    cum = np.concatenate([[0], np.cumsum(zt.values[:-1] * np.diff(zt.index.values))])
    ax.plot(zt.index, cum, color=RAMP[i], lw=1.0, ls=(0, (3, 2)))
ax.axhline(0, color=INK2, lw=0.6)
ax.set_xlabel('Time (h)')
ax.set_ylabel('Δ net OD$_{600}$ since 21.6 h\n(culture − control)')
ax.set_xlim(20, 157)
h, l = ax.get_legend_handles_labels()
h.append(mpl.lines.Line2D([], [], color=INK2, lw=1.0, ls=(0, (3, 2))))
l.append('Predicted (dashed)')
ax.set_ylim(-0.12, 0.42)
ax.legend(h, l, loc='upper left', fontsize=6.3, ncol=3, handlelength=1.3, columnspacing=0.8)

# (D) detectabilidad
ax = axs[1, 1]
for i, m in enumerate(MULTS):
    ax.plot(NS, pw[m].values, '-o', color=RAMP4[i], lw=1.4, ms=4, label=('%d× predicted signal' % m) if m > 1 else 'Predicted signal')
ax.axhline(0.8, color=INK2, lw=0.6, ls=(0, (3, 2)))
ax.text(NS[-1], 0.82, '80%', ha='right', va='bottom', color=INK2, fontsize=6.5)
ax.set_xscale('log')
ax.set_xticks(NS)
ax.set_xticklabels([str(n) for n in NS])
ax.minorticks_off()
ax.set_ylim(0, 1.02)
ax.set_xlabel('Number of cultures (paired)')
ax.set_ylabel('P(Anderson–Rubin set excludes 0)')
ax.legend(loc='lower right', fontsize=6.5, handlelength=1.4)

for ax, lab in zip(axs.flat, ['(A)', '(B)', '(C)', '(D)']):
    bb = ax.get_position()
    fig.text(bb.x0 - 0.065, bb.y1 + 0.02, lab, fontsize=9, fontweight='bold', color=INK, ha='left', va='bottom')

fig.savefig(os.path.join(OUT, 'fig_empirical.pdf'))
fig.savefig(os.path.join(OUT, 'fig_empirical.png'), dpi=200)
plt.show()
""")

md("## Tabla LaTeX")

code(r"""
def ci(v):
    return '$[%.2f,\\ %.2f]$' % v
rows = [('Calibration plate (2, 7 g\\,L$^{-1}$; blanks of one medium)', S_cal, plac_cal.t),
        ('Paired-blank plate (5--15 g\\,L$^{-1}$; matched controls)', S_par, plac_par.t)]
lines = [r'\begin{tabular}{l r r r r c c c c}', r'\toprule',
         r'Plate & $N$ & $F$ & RF $t$ & Placebo $t$ & OLS & 2SLS & Sign-restr. & Anderson--Rubin \\', r'\midrule']
for name, S_, pt in rows:
    lines.append('%s & %d & %.1f & %.1f & %.1f & $%.2f$ & $%.2f$ & $%.2f$ & $%s$ \\\\' % (
        name, S_['N'], S_['F'], S_['rf_t'], pt, S_['ols'], S_['tsls'], S_['signr'], S_['ar']))
lines += [r'\bottomrule', r'\end{tabular}']
tab = '\n'.join(lines)
open(os.path.join(OUT, 'tab_empirical_both.tex'), 'w').write(tab + '\n')
print(tab)
print('IC 2SLS calibración %s, pareada %s' % (ci(S_cal['tsls_ci']), ci(S_par['tsls_ci'])))
print('IC OLS calibración %s, pareada %s' % (ci(S_cal['ols_ci']), ci(S_par['ols_ci'])))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/empirical_figure.ipynb')
print('ok')
