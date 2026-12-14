"""Builds notebooks/empirical_beta1_paired.ipynb (run from the repository root)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Estimación de $\beta_1$ en la placa con blancos pareados (8–14 oct)

Quince pares de pozos adyacentes, cada pozo inoculado con su control sin inocular del mismo medio, con extracto de
levadura a 5, 7.5, 10, 12.5 y 15 (columna `ye_pct`, tratada como g/L). El blanco pareado elimina por diseño el
efecto óptico propio de cada concentración y los gradientes de posición, que en la placa del 16–23 oct violaban la
restricción de exclusión.

Como la OD neta (inoculado − blanco) cruza el cero, se trabaja con la tasa **absoluta**:
$Y_{it}=\Delta(O^{\rm inoc}_{it}-O^{\rm blank}_{it})/\Delta t$ (OD h$^{-1}$), el regresor generado es el crecimiento absoluto
que predice \gsmm{} a lo largo de la trayectoria medida, $X_{it}=\mu_{it}\max(O^{\rm net}_{it},0)$, y el instrumento es el
crecimiento absoluto predicho desde el medio asignado, promediado sobre $S=200$ draws de $\eta$.
$\beta_1=1$ significa que la OD neta crece lo que el modelo predice.

1. Régimen y signo de la primera etapa en los cinco niveles.
2. Instrumento simulado.
3. Datos pareados, $Y$, $X$.
4. Estimadores: OLS, within-par, 2SLS, DDML-SIV, estimador insesgado con signo conocido, conjunto AR exacto.
5. Diagnóstico de exclusión por tramos y placebo en la fase lag.
""")

code(r"""
import os, sys, warnings
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import skewnorm
warnings.filterwarnings('ignore')
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
sys.path.insert(0, os.path.abspath('code/scripts'))
sys.path.insert(0, os.path.abspath('code'))
import dfba_isru as D
from Major_v2 import ETA_ALPHA, ETA_XI, ETA_OMEGA
from empirical_tools import (resid, cl_iv, cl_first_stage_F, rf_fs_cov, unbiased_iv, ar_set, fmt_ar)

MODEL = 'model/iSRU780_fixed.xml'
PLATE = 'data/plate/placa_YE_mapa_corregido_largo.csv'
CALIB = 'results/dfba/calibration.csv'
OUT = 'results/empirical_paired'
os.makedirs(OUT, exist_ok=True)
T_START, T_STOP, STEP_H = D.LAG, D.T_END, 3
S_DRAWS, N_ETA_GRID, K_FOLDS, N_SPLITS, LEVEL = 200, 25, 5, 10, 0.95
rng = np.random.default_rng(20261212)

m, aa = D.load(MODEL)
cal = pd.read_csv(CALIB, index_col=0).iloc[:, 0]
s_cal, f_cal = float(cal['s']), float(cal['f'])
L = pd.read_csv(PLATE)
CONC = sorted(L.ye_pct.unique())
print('niveles:', CONC, '| pares:', L.pair_id.nunique())
""")

md("## 1. Régimen de cada nivel")

code(r"""
LSET = ['EX_glyc_e', 'EX_pyr_e']
for c in CONC:
    tr, pr = D.dfba(m, aa, c, s_cal, f_cal, eta=1.0, keep_prices=True)
    print('YE %5.1f  mu inicial %.4f  OD final %.3f  precio min glicerol %.3f piruvato %.3f'
          % (c, tr.mu.iloc[0], tr.X_od.iloc[-1], pr[LSET[0]].min(), pr[LSET[1]].min()))
""")

md(r"""
## 2. Instrumento simulado

$\widehat X^{\rm cond}_{c,t}=S^{-1}\sum_s\mu_c(t;\eta_s)\,B^{\rm OD}_c(t;\eta_s)$, crecimiento absoluto predicho (OD h$^{-1}$).
""")

code(r"""
eta_draws = skewnorm.rvs(ETA_ALPHA, loc=ETA_XI, scale=ETA_OMEGA, size=S_DRAWS, random_state=rng)
grid = np.quantile(eta_draws, np.linspace(0, 1, N_ETA_GRID))
Zcurve = {}
for c in CONC:
    paths = [D.dfba(m, aa, c, s_cal, f_cal, eta=e)[0] for e in grid]
    tg = paths[0].t.values
    G = np.array([(p.mu * p.X_od).values for p in paths])
    draws = np.array([[np.interp(e, grid, G[:, j]) for j in range(G.shape[1])] for e in eta_draws])
    Zcurve[c] = (tg, draws.mean(0))
Zfun = lambda c, t: np.interp(t, *Zcurve[c])
tt = np.arange(T_START, T_STOP, 1.0)
Zmat = np.array([Zfun(c, tt) for c in CONC])
print('crecimiento absoluto predicho no decreciente en la concentración en %.0f%% de los tiempos'
      % (100 * np.mean((np.diff(Zmat, axis=0) >= -1e-12).all(axis=0))))
""")

md("## 3. Datos pareados")

code(r"""
P = L.pivot_table(index='time_h', columns='well', values='od_raw')
times = P.index.values
grid_t = [times[times >= T_START - 1e-9][0]]
for t in times:
    if t >= grid_t[-1] + STEP_H - 1e-6 and t <= T_STOP + 1e-9:
        grid_t.append(t)
grid_t = np.array(grid_t)

pairs = L.drop_duplicates('pair_id')[['pair_id']].copy()
rows = []
for pid in sorted(L.pair_id.unique()):
    sub = L[L.pair_id == pid].drop_duplicates('well')
    wi = sub[sub.role == 'inoculated'].well.iloc[0]
    wb = sub[sub.role != 'inoculated'].well.iloc[0]
    c = sub.ye_pct.iloc[0]
    for t in times:
        rows.append(dict(pair=pid, conc=c, time_h=t, O_inoc=P.at[t, wi], O_blank=P.at[t, wb]))
H = pd.DataFrame(rows)
H['net'] = H.O_inoc - H.O_blank

S = H[H.time_h.isin(grid_t)].sort_values(['pair', 'time_h']).copy()
S['dt'] = S.groupby('pair').time_h.shift(-1) - S.time_h
S['Y'] = (S.groupby('pair').net.shift(-1) - S.net) / S.dt

def replay(c, t_obs, net_obs):
    C = {ex: f_cal * c * D.AA_MMOL_PER_G / len(aa) for ex in aa}
    out = []
    with m:
        D.base_medium(m)
        for k, t in enumerate(t_obs):
            for ex in aa:
                m.reactions.get_by_id(ex).lower_bound = -s_cal * D.VMAX * C[ex] / (D.KM + C[ex])
            sol = m.optimize()
            ok = sol.status == 'optimal'
            mu = sol.objective_value if ok else 0.0
            Bod = max(net_obs[k], 0.0)
            out.append(mu * Bod)
            if k + 1 < len(t_obs):
                dt = t_obs[k + 1] - t
                for ex in aa:
                    v = sol.fluxes[ex] if ok else 0.0
                    C[ex] = max(0.0, C[ex] + v * D.OD_TO_GDW * Bod * dt)
    return np.array(out)

S['X'] = np.nan
for pid, g in S.groupby('pair'):
    S.loc[g.index, 'X'] = replay(g.conc.iloc[0], g.time_h.values, g.net.values)
S['Z'] = [Zfun(c, t) for c, t in zip(S.conc, S.time_h)]
d = S.dropna(subset=['Y']).reset_index(drop=True)
print('observaciones %d (%d pares x %d tiempos), ventana %.1f-%.1f h'
      % (len(d), d.pair.nunique(), d.time_h.nunique(), d.time_h.min(), d.time_h.max()))
print(d.groupby('conc')[['Y', 'X', 'Z']].mean().round(5))
""")

md("## 4. Estimadores")

code(r"""
gid = pd.factorize(d.pair)[0]
N = gid.max() + 1
W = np.column_stack([np.ones(len(d)), pd.get_dummies(d.time_h.astype(str), drop_first=True, dtype=float)])
Y, X, Z = d.Y.values, d.X.values, d.Z.values
y, x, z = resid(Y, W), resid(X, W), resid(Z, W)
crit = stats.f.ppf(LEVEL, 1, N - 1)
tcrit = stats.t.ppf(0.5 + LEVEL / 2, N - 1)

res = {}
res['OLS'] = cl_iv(y, x, x, gid)
Wfe = np.column_stack([pd.get_dummies(d.pair, dtype=float), W[:, 1:]])
yf, xf = resid(Y, Wfe), resid(X, Wfe)
res['Within-pair'] = cl_iv(yf, xf, xf, gid)
res['2SLS'] = cl_iv(y, x, z, gid)
F_2sls = cl_first_stage_F(x, z, gid)

def ddml_once(seed):
    r = np.random.default_rng(seed)
    fold = r.permutation(np.arange(N) % K_FOLDS)[gid]
    yt, xt, zt = np.empty_like(Y), np.empty_like(X), np.empty_like(Z)
    for k in range(K_FOLDS):
        tr, te = fold != k, fold == k
        for v, o in ((Y, yt), (X, xt), (Z, zt)):
            o[te] = v[te] - W[te] @ np.linalg.lstsq(W[tr], v[tr], rcond=None)[0]
    return (*cl_iv(yt, xt, zt, gid), yt, xt, zt)

runs = [ddml_once(20261212 + j) for j in range(N_SPLITS)]
ths = np.array([r_[0] for r_ in runs])
j_med = int(np.argsort(ths)[len(ths) // 2])
th_dd = np.median(ths)
se_dd = np.sqrt(np.median([r_[1] ** 2 + (r_[0] - th_dd) ** 2 for r_ in runs]))
res['DDML-SIV'] = (th_dd, se_dd)
_, _, yt, xt, zt = runs[j_med]
F_dd = cl_first_stage_F(xt, zt, gid)

xi1, xi2, Sig = rf_fs_cov(y, x, z, gid)
beta_U = unbiased_iv(xi1, xi2, Sig, sign=1.0)
ar_kind, ar_val = ar_set(yt, xt, zt, gid, crit)
ar2_kind, ar2_val = ar_set(y, x, z, gid, crit)

for k, (th, se) in res.items():
    print('%-12s beta1 = %8.3f  SE %7.3f  IC95 [%.3f, %.3f]' % (k, th, se, th - tcrit * se, th + tcrit * se))
print('Insesgado (signo +) beta1 = %.3f' % beta_U)
print('F primera etapa: 2SLS %.2f, DDML-SIV %.2f' % (F_2sls, F_dd))
print('forma reducida %.3f (t %.2f); primera etapa %.3f (t %.2f)' % (xi1, xi1 / np.sqrt(Sig[0, 0]), xi2, xi2 / np.sqrt(Sig[1, 1])))
print('AR 95%% (residuos DDML): %s | AR 95%% (residuos 2SLS): %s' % (fmt_ar(ar_kind, ar_val), fmt_ar(ar2_kind, ar2_val)))
""")

md(r"""
## 5. Diagnóstico de exclusión

Diferencia por tramos en la tasa absoluta neta observada por unidad de crecimiento predicho (pendiente de $Y$ sobre
$\widehat X^{\rm cond}$ con efectos fijos de tiempo), frente a la pendiente unitaria que implica $\beta_1=1$, y placebo
en la fase lag (5–21 h), donde el modelo no predice crecimiento y se usa la concentración como regresor.
""")

code(r"""
Hh = H.sort_values(['pair', 'time_h']).copy()
Hh['dt'] = Hh.groupby('pair').time_h.shift(-1) - Hh.time_h
Hh['Yh'] = (Hh.groupby('pair').net.shift(-1) - Hh.net) / Hh.dt
Hh = Hh.dropna(subset=['Yh'])
Hh['Zh'] = [Zfun(c, t) if t >= T_START else 0.0 for c, t in zip(Hh.conc, Hh.time_h)]

def seg(lo, hi, reg):
    g = Hh[(Hh.time_h >= lo) & (Hh.time_h < hi)]
    Wd = np.column_stack([np.ones(len(g)), pd.get_dummies(g.time_h.astype(str), drop_first=True, dtype=float)])
    yy, zz = resid(g.Yh.values, Wd), resid(g[reg].values.astype(float), Wd)
    gg = pd.factorize(g.pair)[0]
    return cl_iv(yy, zz, zz, gg)

diag = []
b, se = seg(5, T_START, 'conc')
diag.append(dict(tramo='placebo 5-21 h (por g/L)', coef=b, se=se, t=b / se))
for lo, hi in [(T_START, 60), (60, 110), (110, T_STOP)]:
    b, se = seg(lo, hi, 'Zh')
    diag.append(dict(tramo='%.0f-%.0f h (Y sobre Z)' % (lo, hi), coef=b, se=se, t=b / se))
diag = pd.DataFrame(diag)
print(diag.round(4).to_string(index=False))

lines = [r'\begin{tabular}{lccc}', r'\toprule',
         r'Estimator & $\hat\beta_1$ & 95\% interval & First-stage $F$ \\', r'\midrule']
for k in ['OLS', 'Within-pair', '2SLS', 'DDML-SIV']:
    th, se = res[k]
    Fv = {'2SLS': F_2sls, 'DDML-SIV': F_dd}.get(k)
    lines.append('%-12s & $%.2f$ & $[%.2f,\\ %.2f]$ & %s \\\\' % (k, th, th - tcrit * se, th + tcrit * se,
                 '--' if Fv is None else '$%.1f$' % Fv))
lines.append('Sign-restricted unbiased & $%.2f$ & -- & -- \\\\' % beta_U)
lines.append('Anderson--Rubin & -- & $%s$ & -- \\\\' % fmt_ar(ar_kind, ar_val))
lines += [r'\bottomrule', r'\end{tabular}']
tab = '\n'.join(lines)
open(os.path.join(OUT, 'tab_empirical_paired.tex'), 'w').write(tab + '\n')
print(tab)
d.to_csv(os.path.join(OUT, 'paired_panel.csv'), index=False)
diag.to_csv(os.path.join(OUT, 'exclusion_diagnostic_paired.csv'), index=False)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/empirical_beta1_paired.ipynb')
print('ok')
