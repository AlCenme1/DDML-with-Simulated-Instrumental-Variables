import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Estimación empírica de $\beta_1$ en la placa de calibración

Sección `sec:empirical` del manuscrito. Ejecutar desde la raíz del repositorio
`DDML-with-Simulated-Instrumental-Variables`, celda por celda.

1. Configuración y carga del modelo, con la misma calibración $(s,f)$ de la Figura 1.
2. Régimen de la placa, con los precios sombra de glicerol y piruvato a 2 y 7 g/L y $t^*_c$.
3. Instrumento simulado $\widehat X^{\mathrm{cond}}_{c,t}$, con $S=200$ draws de $\eta$.
4. Lectura de la placa, $B_{it}$, $Y_{it}$ y controles.
5. Regresor generado $X_{it}$, con la dFBA reproducida sobre la trayectoria medida de cada pozo.
6. Estimadores OLS, within, 2SLS y DDML-SIV, más el conjunto Anderson–Rubin exacto.
6b. Diagnóstico de exclusión por tramos de tiempo.
7. Tabla LaTeX y valores para reemplazar los `\pending{}`.
""")

code(r"""
import os, re, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import skewnorm
import cobra

warnings.filterwarnings('ignore')
if os.path.basename(os.getcwd()) == 'notebooks':   # abierto desde notebooks/
    os.chdir('..')
sys.path.insert(0, os.path.abspath('code/scripts'))
sys.path.insert(0, os.path.abspath('code'))
import dfba_isru as D                       # misma dFBA que la Figura 1
from Major_v2 import ETA_ALPHA, ETA_XI, ETA_OMEGA

# ---------------- rutas ----------------
MODEL = 'model/iSRU780_fixed.xml'     # iSRU780 (Zenodo 10.5281/zenodo.24095846)
PLATE = 'data/plate/placa_YE_16-23oct_formato_largo.csv' # time_h, well, od_raw, condition
CALIB = 'results/dfba/calibration.csv'
OUT   = 'results/empirical'
os.makedirs(OUT, exist_ok=True)

# ---------------- diseño ----------------
OD_TO_GDW = D.OD_TO_GDW      # c_B = 0.4 gDW por unidad de OD
T_START   = D.LAG            # inicio de la ventana (fin de la fase lag, 21.1 h)
T_STOP    = D.T_END          # 156 h
STEP_H    = 3                # una lectura cada 3 h, como en la Sec. calibrated
S_DRAWS   = 200              # draws de eta para el instrumento
N_ETA_GRID = 25              # dFBA exacta en una grilla de eta; los S draws se interpolan
K_FOLDS   = 5
N_SPLITS  = 10               # particiones de cross-fitting (se reporta la mediana)
NET_FLOOR = 1e-3             # piso para log(OD neta)
Y_BASIS   = 'raw'            # 'raw': Y sobre OD cruda, como la Ec. (Yemp) y el análisis de deriva; 'net': OD menos blancos
SEED      = 20261209
LEVEL     = 0.95
rng = np.random.default_rng(SEED)
""")

code(r"""
m, aa = D.load(MODEL)
cal = pd.read_csv(CALIB, index_col=0).iloc[:, 0]
s_cal, f_cal = float(cal['s']), float(cal['f'])
print(m.id, len(m.reactions), 'reacciones;', len(aa), 'aminoácidos con intercambio')
print('calibración  s = %.5f   f = %.5f' % (s_cal, f_cal))
""")

md(r"""
## 2. Régimen de la placa y $t^*_c$

$\mathbf I^{(+)}_{it}=1$ mientras algún sustrato de $\mathcal L=\{\text{glicerol},\text{piruvato}\}$
tenga precio sombra positivo. $t^*_c$ es el primer tiempo en que ambos se anulan.
""")

code(r"""
CONC = (2.0, 7.0)
LSET = ['EX_glyc_e', 'EX_pyr_e']
traj_nom, tstar = {}, {}
for c in CONC:
    tr, pr = D.dfba(m, aa, c, s_cal, f_cal, eta=1.0, keep_prices=True)
    tr = tr.assign(**{k: pr[k].values for k in LSET})
    traj_nom[c] = tr
    off = (tr[LSET] <= 1e-9).all(axis=1)
    tstar[c] = float(tr.t[off].iloc[0]) if off.any() else np.inf
    print('YE %.0f g/L  mu inicial %.4f, final %.4f h^-1 | precio glicerol min %.4f, piruvato min %.4f | t* = %s'
          % (c, tr.mu.iloc[0], tr.mu.iloc[-1], tr[LSET[0]].min(), tr[LSET[1]].min(),
             'no se alcanza (> %.0f h)' % D.T_END if np.isinf(tstar[c]) else '%.1f h' % tstar[c]))
""")

md(r"""
## 3. Instrumento simulado $\widehat X^{\mathrm{cond}}_{c,t}$

$\widehat X^{\mathrm{cond}}_{c,t}=S^{-1}\sum_s \mu^{\mathrm{dFBA}}_c(t;\eta_s)$, con
$\eta_s\sim\mathrm{SN}(\xi=1,\omega=0.1862,\alpha=-0.52)$. La dFBA se resuelve exactamente en una grilla
de `N_ETA_GRID` cuantiles de $\eta$ y cada draw se interpola linealmente en $\eta$.
Pon `N_ETA_GRID = None` para correr los 200 draws completos (≈ 15–30 min).
Usa solo el medio asignado y nunca $O_{it}$.
""")

code(r"""
eta_draws = skewnorm.rvs(ETA_ALPHA, loc=ETA_XI, scale=ETA_OMEGA, size=S_DRAWS, random_state=rng)

def mu_path(c, eta):
    tr, _ = D.dfba(m, aa, c, s_cal, f_cal, eta=eta)
    return tr.t.values, tr.mu.values

Zcurve = {}
for c in CONC:
    if N_ETA_GRID:
        grid = np.quantile(eta_draws, np.linspace(0, 1, N_ETA_GRID))
        paths = [mu_path(c, e) for e in grid]
        tgrid = paths[0][0]
        MU = np.array([p[1] for p in paths])                       # (grid, T)
        draws = np.array([[np.interp(e, grid, MU[:, j]) for j in range(MU.shape[1])]
                          for e in eta_draws])
    else:
        paths = [mu_path(c, e) for e in eta_draws]
        tgrid = paths[0][0]
        draws = np.array([p[1] for p in paths])
    Zcurve[c] = (tgrid, draws.mean(0), draws.std(0))
    print('YE %.0f g/L  Xcond(t0) = %.4f  Xcond(fin) = %.4f h^-1' % (c, draws.mean(0)[0], draws.mean(0)[-1]))

def Zfun(c, t):
    tg, mu_bar, _ = Zcurve[c]
    return np.interp(t, tg, mu_bar)
""")

md(r"""
## 4. Placa: $B_{it}$, $Y_{it}$ y controles

$B_{it}=c_B\,(O_{it}-\bar O^{\mathrm{blank}}_t)$ alimenta la dFBA del regresor generado. $Y_{it}$ es la tasa observada
en diferencias de log entre lecturas consecutivas (cada `STEP_H` h), asignada a $t$. Con `Y_BASIS='raw'` se calcula
sobre $O_{it}$ crudo, como en la Ec. (Yemp) del manuscrito; con `'net'`, sobre la OD menos los blancos (inestable
cuando la OD neta se acerca a cero).
""")

code(r"""
L = pd.read_csv(PLATE)
need = {'time_h', 'well', 'od_raw', 'condition'}
assert need <= set(L.columns), 'faltan columnas: %s' % (need - set(L.columns))
L['row'] = L.well.str[0]
L['col'] = L.well.str[1:].astype(int)
L['blank'] = L.condition.astype(str).str.lower().str.contains('blank')
L['conc'] = pd.to_numeric(L.condition.astype(str).str.extract(r'([\d.]+)')[0], errors='coerce')

blank_t = L[L.blank].groupby('time_h').od_raw.mean()
S = L[~L.blank].copy()
S['od_blank'] = S.time_h.map(blank_t)
S['B'] = OD_TO_GDW * (S.od_raw - S.od_blank)

# rejilla de lecturas cada STEP_H h dentro de la ventana
times = np.sort(S.time_h.unique())
grid_t, nxt = [times[times >= T_START - 1e-9][0]], None
for t in times:
    if t >= grid_t[-1] + STEP_H - 1e-6 and t <= T_STOP + 1e-9:
        grid_t.append(t)
grid_t = np.array(grid_t)
S = S[S.time_h.isin(grid_t)].sort_values(['well', 'time_h'])

S['logB'] = (np.log(S.od_raw) if Y_BASIS == 'raw'
             else np.log(np.clip(S.B / OD_TO_GDW, NET_FLOOR, None)))
S['dt'] = S.groupby('well').time_h.shift(-1) - S.time_h
S['Y'] = (S.groupby('well').logB.shift(-1) - S.logB) / S.dt
# pozos externos del bloque de cultivo (filas B y F, columnas 2 y 11 en la placa del manuscrito)
rmin, rmax, cmin, cmax = S.row.min(), S.row.max(), S.col.min(), S.col.max()
S['edge'] = (S.row.isin([rmin, rmax]) | S.col.isin([cmin, cmax])).astype(int)

print('pozos inoculados: %d  (%s)' % (S.well.nunique(), S.drop_duplicates('well').conc.value_counts().to_dict()))
print('blancos:', sorted(L[L.blank].well.unique()))
print('lecturas en la ventana: %d, de %.1f a %.1f h' % (len(grid_t), grid_t[0], grid_t[-1]))
print('OD cruda media de la placa (para la línea 2433): %.3f' % L[~L.blank].od_raw.mean())
print('OD de los blancos: media %.3f, rango %.3f-%.3f' % (blank_t.mean(), blank_t.min(), blank_t.max()))
""")

md(r"""
## 5. Regresor generado $X_{it}$

Se reproduce la dFBA a lo largo de la trayectoria medida de cada pozo, con $\eta=1$ (lo que haría un
analista): en cada lectura se fijan las cotas de captación con las concentraciones actuales, se resuelve
el FBA y se agotan los sustratos con el flujo óptimo multiplicado por la biomasa **medida** $B_{it}$.
Se parte en `T_START` con el medio inicial; el consumo durante la fase lag se desprecia, como en la Figura 1.
""")

code(r"""
def replay(c, t_obs, B_obs):
    C = {ex: f_cal * c * D.AA_MMOL_PER_G / len(aa) for ex in aa}
    mus = []
    with m:
        D.base_medium(m)
        for k, t in enumerate(t_obs):
            for ex in aa:
                m.reactions.get_by_id(ex).lower_bound = -s_cal * D.VMAX * C[ex] / (D.KM + C[ex])
            sol = m.optimize()
            ok = sol.status == 'optimal'
            mus.append(sol.objective_value if ok else 0.0)
            if k + 1 < len(t_obs):
                dt = t_obs[k + 1] - t
                Bk = max(B_obs[k], 0.0)
                for ex in aa:
                    v = sol.fluxes[ex] if ok else 0.0
                    C[ex] = max(0.0, C[ex] + v * Bk * dt)
    return np.array(mus)

S['X'] = np.nan
for w, g in S.groupby('well'):
    S.loc[g.index, 'X'] = replay(g.conc.iloc[0], g.time_h.values, g.B.values)
S['Z'] = [Zfun(c, t) for c, t in zip(S.conc, S.time_h)]
S['Ipos'] = [1 if t < tstar[c] else 0 for c, t in zip(S.conc, S.time_h)]

d = S.dropna(subset=['Y']).query('Ipos == 1').reset_index(drop=True)
print('observaciones en la ventana: %d  (%d pozos x ~%d tiempos)' % (len(d), d.well.nunique(), len(d) / d.well.nunique()))
print(d.groupby('conc')[['X', 'Z', 'Y']].agg(['mean', 'std']).round(4))
""")

md(r"""
## 6. Estimadores

Controles $\mathbf W_{it}$: efectos fijos de tiempo, fila, columna y pozos externos del bloque de cultivo. Errores agrupados por pozo ($N$ clusters).
DDML-SIV es el score PLIV con cross-fitting por pozo ($K=5$) y nuisances lineales en $\mathbf W$,
mediana sobre `N_SPLITS` particiones. El conjunto AR se obtiene invirtiendo exactamente la desigualdad cuadrática
$N\bar s(b)^2\le F_{1,N-1;0.95}\,S(b)$.
""")

code(r"""
wells = d.well.values
uw, gid = np.unique(wells, return_inverse=True)
N = len(uw)
FE_t = pd.get_dummies(d.time_h.astype(str), drop_first=True, dtype=float)
FE_r = pd.get_dummies(d.row, prefix='r', drop_first=True, dtype=float)
FE_c = pd.get_dummies(d.col.astype(str), prefix='c', drop_first=True, dtype=float)
W = np.column_stack([np.ones(len(d)), FE_t, FE_r, FE_c, d.edge.values])
Y, X, Z = d.Y.values, d.X.values, d.Z.values
crit = stats.f.ppf(LEVEL, 1, N - 1)
tcrit = stats.t.ppf(0.5 + LEVEL / 2, N - 1)

def resid(v, A):
    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]

def cl_iv(y, x, z, g):
    # theta = sum z y / sum z x (variables ya residualizadas), SE agrupado por pozo
    th = (z @ y) / (z @ x)
    e = y - th * x
    sc = np.bincount(g, weights=z * e)
    G = len(sc)
    V = (sc @ sc) * G / (G - 1) / (z @ x) ** 2
    return th, np.sqrt(V)

def cl_first_stage_F(x, z, g):
    pi = (z @ x) / (z @ z)
    sc = np.bincount(g, weights=z * (x - pi * z))
    G = len(sc)
    V = (sc @ sc) * G / (G - 1) / (z @ z) ** 2
    return pi ** 2 / V

res = {}
# OLS
yw, xw, zw = resid(Y, W), resid(X, W), resid(Z, W)
res['OLS'] = cl_iv(yw, xw, xw, gid)
# within-well (FE de pozo + tiempo; fila/col/borde quedan absorbidos)
Wfe = np.column_stack([pd.get_dummies(d.well, dtype=float), FE_t])
yf, xf = resid(Y, Wfe), resid(X, Wfe)
res['Within-well'] = cl_iv(yf, xf, xf, gid)
# 2SLS (exactamente identificado)
res['2SLS'] = cl_iv(yw, xw, zw, gid)
F_2sls = cl_first_stage_F(xw, zw, gid)

# DDML-SIV
def ddml_once(seed):
    r = np.random.default_rng(seed)
    fold_of_well = r.permutation(np.arange(N) % K_FOLDS)
    fold = fold_of_well[gid]
    yt, xt, zt = np.empty_like(Y), np.empty_like(X), np.empty_like(Z)
    for k in range(K_FOLDS):
        tr, te = fold != k, fold == k
        for v, out in ((Y, yt), (X, xt), (Z, zt)):
            b = np.linalg.lstsq(W[tr], v[tr], rcond=None)[0]
            out[te] = v[te] - W[te] @ b
    th, se = cl_iv(yt, xt, zt, gid)
    return th, se, yt, xt, zt

runs = [ddml_once(SEED + j) for j in range(N_SPLITS)]
ths = np.array([r_[0] for r_ in runs])
j_med = int(np.argsort(ths)[len(ths) // 2])
th_dd = np.median(ths)
se_dd = np.sqrt(np.median([r_[1] ** 2 + (r_[0] - th_dd) ** 2 for r_ in runs]))   # ajuste de Chernozhukov et al.
res['DDML-SIV'] = (th_dd, se_dd)
_, _, yt, xt, zt = runs[j_med]
F_dd = cl_first_stage_F(xt, zt, gid)
rf = cl_iv(yt, zt, zt, gid)          # forma reducida: Y sobre el instrumento

# Anderson-Rubin exacto (inversión de la cuadrática)
def ar_set(y, x, z, g, c):
    a = np.bincount(g, weights=z * y)       # s_i(b) = a_i - b d_i
    dd = np.bincount(g, weights=z * x)
    n = len(a)
    va, vd = a.var(ddof=1), dd.var(ddof=1)
    cad = np.cov(a, dd, ddof=1)[0, 1]
    A = n * dd.mean() ** 2 - c * vd
    B = -2 * n * a.mean() * dd.mean() + 2 * c * cad
    C = n * a.mean() ** 2 - c * va
    disc = B * B - 4 * A * C
    if abs(A) < 1e-14:
        if abs(B) < 1e-14:
            return ('all' if C <= 0 else 'empty', None)
        r0 = -C / B
        return ('ray_le', r0) if B > 0 else ('ray_ge', r0)
    if disc < 0:
        return ('empty', None) if A > 0 else ('all', None)
    r1, r2 = sorted([(-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)])
    return ('bounded', (r1, r2)) if A > 0 else ('union', (r1, r2))

ar_kind, ar_val = ar_set(yt, xt, zt, gid, crit)

def fmt_ar(kind, v):
    if kind == 'bounded': return '[%.2f,\\ %.2f]' % v
    if kind == 'union':   return '(-\\infty,\\ %.2f]\\cup[%.2f,\\ \\infty)' % v
    if kind == 'all':     return '(-\\infty,\\ \\infty)'
    if kind == 'empty':   return '\\emptyset'
    if kind == 'ray_le':  return '(-\\infty,\\ %.2f]' % v
    return '[%.2f,\\ \\infty)' % v

print('N = %d pozos, F crítico = %.3f' % (N, crit))
for k, (th, se) in res.items():
    print('%-12s beta1 = %8.3f   SE = %7.3f   IC95 = [%.3f, %.3f]' % (k, th, se, th - tcrit * se, th + tcrit * se))
print('F primera etapa (cluster): 2SLS %.2f   DDML-SIV %.2f' % (F_2sls, F_dd))
print('forma reducida  pi = %.3f  SE = %.3f  t = %.2f' % (rf[0], rf[1], rf[0] / rf[1]))
print('DDML-SIV, rango sobre %d particiones: %.3f a %.3f' % (N_SPLITS, ths.min(), ths.max()))
print('Conjunto AR 95%%: %s  -> %s' % (ar_kind, fmt_ar(ar_kind, ar_val)))
""")

md(r"""
## 6b. Diagnóstico de exclusión

AR es válido con instrumentos débiles, no con instrumentos inválidos. Si la concentración mueve la OD por otra vía
que el crecimiento (turbidez propia del medio, evaporación distinta por concentración), la forma reducida lo recoge.
Se estima, por tramos de tiempo, la diferencia 7 − 2 g/L en $\Delta\log O_{it}$ por hora (lecturas horarias), con
efectos fijos de tiempo, fila y columna y errores agrupados por pozo, junto con la diferencia que predice el modelo.
El tramo 5–21 h (fase lag) es un placebo, porque ahí el modelo no predice crecimiento.
""")

code(r"""
H = L[~L.blank].sort_values(['well', 'time_h']).copy()
H['lo'] = np.log(H.od_raw)
H['dt'] = H.groupby('well').time_h.shift(-1) - H.time_h
H['Yh'] = (H.groupby('well').lo.shift(-1) - H.lo) / H.dt
H['c7'] = (H.conc == 7.0).astype(float)
H = H.dropna(subset=['Yh'])

def seg_diff(lo, hi):
    g = H[(H.time_h >= lo) & (H.time_h < hi)]
    Wd = pd.get_dummies(g[['time_h', 'row', 'col']].astype(str), drop_first=True, dtype=float)
    Wd.insert(0, 'c', 1.0)
    Wd = Wd.values
    y, z = resid(g.Yh.values, Wd), resid(g.c7.values, Wd)
    gg = pd.factorize(g.well)[0]
    b = (z @ y) / (z @ z)
    sc = np.bincount(gg, weights=z * (y - b * z))
    G = len(sc)
    se = np.sqrt(sc @ sc * G / (G - 1)) / (z @ z)
    tt = np.linspace(max(lo, T_START), hi, 50)
    pred = np.mean(Zfun(7.0, tt) - Zfun(2.0, tt)) if hi > T_START else 0.0
    return b, se, pred

rows = []
for lo, hi in [(5, T_START), (T_START, 60), (60, 110), (110, T_STOP)]:
    b, se, pred = seg_diff(lo, hi)
    rows.append(dict(tramo='%.0f-%.0f h' % (lo, hi), obs=b, se=se, t=b / se, pred=pred))
diag = pd.DataFrame(rows)
print(diag.round(5).to_string(index=False))
med = L.groupby(['condition', 'time_h']).od_raw.median().unstack(0)
for t in [5, 21, 60]:
    tt = med.index[np.argmin(np.abs(med.index - t))]
    print('OD cruda mediana a %3.0f h  ' % tt + '  '.join('%s %.3f' % (k, v) for k, v in med.loc[tt].items()))
diag.to_csv(os.path.join(OUT, 'exclusion_diagnostic.csv'), index=False)

# Sensibilidad post hoc: misma estimación sin el tramo 21-60 h (no es una prueba, sólo muestra la fragilidad)
T_SENS = 60.0
ds = d[d.time_h >= T_SENS].reset_index(drop=True)
gs = pd.factorize(ds.well)[0]
Ws = np.column_stack([np.ones(len(ds)),
                      pd.get_dummies(ds.time_h.astype(str), drop_first=True, dtype=float),
                      pd.get_dummies(ds.row, drop_first=True, dtype=float),
                      pd.get_dummies(ds.col.astype(str), drop_first=True, dtype=float), ds.edge.values])
ys, xs, zs = resid(ds.Y.values, Ws), resid(ds.X.values, Ws), resid(ds.Z.values, Ws)
sens_2sls = cl_iv(ys, xs, zs, gs)
sens_ar = ar_set(ys, xs, zs, gs, stats.f.ppf(LEVEL, 1, gs.max()))
print('Sin 21-60 h (t >= %.0f h): 2SLS %.3f (SE %.3f); AR %s' % (T_SENS, *sens_2sls, fmt_ar(*sens_ar)))
""")

md(r"""
## 7. Tabla LaTeX y valores para los `\pending{}`
""")

code(r"""
def row(name, th, se, F=None):
    lo, hi = th - tcrit * se, th + tcrit * se
    return '%-15s & $%.2f$ & $[%.2f,\\ %.2f]$ & %s \\\\' % (
        name, th, lo, hi, '--' if F is None else '$%.2f$' % F)

lines = [
    r'\begin{tabular}{lccc}', r'\toprule',
    r'Estimator & $\hat\beta_1$ & 95\% interval & First-stage $F$ \\', r'\midrule',
    row('OLS', *res['OLS']),
    row('Within-well', *res['Within-well']),
    row('2SLS', *res['2SLS'], F=F_2sls),
    row('DDML-SIV', *res['DDML-SIV'], F=F_dd),
    'Anderson--Rubin & -- & $%s$ & -- \\\\' % fmt_ar(ar_kind, ar_val),
    r'\bottomrule', r'\end{tabular}']
tab = '\n'.join(lines)
open(os.path.join(OUT, 'tab_empirical.tex'), 'w').write(tab + '\n')
print(tab)

# Señal predicha y dispersión de Y para el texto de Resultados
win = d.groupby(['conc', 'time_h']).Z.first().unstack(0)
dmu = (win[7.0] - win[2.0]).mean()
sdY = d.Y.std()
pend = {
    'N (pozos)': N,
    'ventana (h)': '%.1f-%.1f' % (d.time_h.min(), d.time_h.max()),
    't*_2, t*_7': (tstar[2.0], tstar[7.0]),
    'Delta mu predicha media (h^-1)': round(dmu, 4),
    'sd de Y observada (h^-1)': round(sdY, 4),
    'razón señal/ruido': round(dmu / sdY, 3),
    'F primera etapa 2SLS / DDML-SIV': (round(float(F_2sls), 2), round(float(F_dd), 2)),
    'forma reducida (pi, t)': (round(float(rf[0]), 3), round(float(rf[0] / rf[1]), 2)),
    'diferencia 7-2 obs. 21-60 h (h^-1, t)': (round(float(diag.obs[1]), 4), round(float(diag.t[1]), 1)),
    'diferencia 7-2 pred. 21-60 h (h^-1)': round(float(diag.pred[1]), 4),
    'placebo 5-21 h (h^-1, t)': (round(float(diag.obs[0]), 4), round(float(diag.t[0]), 2)),
    'sensibilidad t>=60 h: 2SLS, AR': (round(float(sens_2sls[0]), 2), fmt_ar(*sens_ar)),
    'OD cruda media (línea 2433)': round(L[~L.blank].od_raw.mean(), 3),
}
for k, v in pend.items():
    print('%-34s %s' % (k, v))
pd.Series({k: str(v) for k, v in pend.items()}).to_csv(os.path.join(OUT, 'pending_values.csv'))
d.to_csv(os.path.join(OUT, 'empirical_panel.csv'), index=False)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/empirical_beta1.ipynb')
print('ok')
