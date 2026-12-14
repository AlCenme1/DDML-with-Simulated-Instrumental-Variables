"""Builds notebooks/sign_restricted_iv_sim.ipynb (run from the repository root)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Estimador insesgado con signo conocido de la primera etapa

Andrews y Armstrong (2017, *Quantitative Economics* 8:479–503) dan el único estimador insesgado para un
instrumento cuando se conoce el signo de la primera etapa. Con el instrumento simulado
$\widehat X^{\mathrm{cond}}\approx E[X\mid J]$, el signo es positivo por construcción, porque
$\mathrm{Cov}(X, E[X\mid J])=\mathrm{Var}(E[X\mid J])\ge 0$.

Con $\xi_1$ y $\xi_2$ los coeficientes de forma reducida y primera etapa y $\Sigma$ su covarianza (agrupada por cultivo),

$$\hat\tau=\frac{1}{\sigma_2}\,\frac{1-\Phi(\xi_2/\sigma_2)}{\phi(\xi_2/\sigma_2)},\qquad
\hat\beta_U=\frac{\sigma_{12}}{\sigma_2^2}+\hat\tau\Big(\xi_1-\frac{\sigma_{12}}{\sigma_2^2}\,\xi_2\Big).$$

$E[\hat\tau]=1/\pi$ (integración por partes), así que $\hat\beta_U$ es insesgado bajo normalidad, pero tiene varianza infinita:
se reportan sesgo mediano y error absoluto mediano (MAD), como en el resto del paper.

1. Verificación exacta con $(\xi_1,\xi_2)$ normales.
2. Diseño del paper con asignación por cultivo, una sola regresión endógena (régimen limitante, como en la placa),
   deriva AR(1) o empírica (placa 16–23 oct), $N\in\{15,30,60\}$, $T=50$, instrumentos fuertes y débiles.
""")

code(r"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import skewnorm
if os.path.basename(os.getcwd()) == 'notebooks':
    os.chdir('..')
sys.path.insert(0, os.path.abspath('code'))
from empirical_tools import unbiased_iv, rf_fs_cov, cl_iv, ar_set, resid
OUT = 'results/sign_restricted'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261212)
""")

md("## 1. Verificación exacta")

code(r"""
rows = []
S = np.array([[1.0, 0.6], [0.6, 1.0]])
Lc = np.linalg.cholesky(S)
for pi in [0.1, 0.3, 1.0, 3.0]:
    beta = 1.0
    e = rng.standard_normal((1_000_000, 2)) @ Lc.T
    xi1, xi2 = beta * pi + e[:, 0], pi + e[:, 1]
    bu, b2 = unbiased_iv(xi1, xi2, S), xi1 / xi2
    rows.append(dict(pi=pi, med_U=np.median(bu) - beta, MAD_U=np.median(abs(bu - beta)),
                     med_2SLS=np.median(b2) - beta, MAD_2SLS=np.median(abs(b2 - beta))))
exact = pd.DataFrame(rows)
print(exact.round(3).to_string(index=False))
""")

md(r"""
## 2. Diseño calibrado

$\eta_i\sim\mathrm{SN}(1,0.1862,-0.52)$; deriva $a_{it}$ AR(1) ($\phi=0.7$, sd 0.1) o trayectorias de desviación de la placa
(remuestreo de pozos con desfase aleatorio, cada 3 h). Perturbación $H_i\in\{-1,0,1\}$ asignada al azar y balanceada.
$X_{it}=\mu_{\max}\eta_{it}\exp(s_n\pi H_i)$, $Y_{it}=\beta_1X_{it}+\rho(\eta_{it}-E\eta)+\upsilon_{it}$, $\beta_1=1$, $\sigma_\upsilon=0.1$,
$\pi=1.06$ (como en la Sec. calibrated). Instrumento $Z_i=E[X\mid H_i]$ (proyección oráculo, como en el paper).
Débil: $s_n=(NT)^{-1/2}$.
""")

code(r"""
MU, PI, SIG_U, BETA, T = 0.0398, 1.06, 0.1, 1.0, 50
A_SN, XI, OM = -0.52, 1.0, 0.1862
dlt = A_SN / np.sqrt(1 + A_SN ** 2)
E_ETA = XI + OM * dlt * np.sqrt(2 / np.pi)

D = pd.read_csv('data/plate/drift_empirical_plate_16-23oct.csv').set_index('time_h')
Dv = D.values  # horas x pozos
step = 3
max_off = Dv.shape[0] - step * (T - 1) - 1

def drift(N, kind, r):
    if kind == 'AR1':
        phi, sd = 0.7, 0.1
        a = np.zeros((N, T))
        a[:, 0] = r.normal(0, sd, N)
        e_sd = sd * np.sqrt(1 - phi ** 2)
        for t in range(1, T):
            a[:, t] = phi * a[:, t - 1] + r.normal(0, e_sd, N)
        return a
    w = r.integers(0, Dv.shape[1], N)
    off = r.integers(0, max_off + 1, N)
    idx = off[:, None] + step * np.arange(T)[None, :]
    return Dv[idx, w[:, None]]

def one_rep(N, strong, rho, kind, r):
    s_n = 1.0 if strong else 1.0 / np.sqrt(N * T)
    H = np.resize([-1.0, 0.0, 1.0], N)
    r.shuffle(H)
    eta = skewnorm.rvs(A_SN, loc=XI, scale=OM, size=N, random_state=r)
    et = eta[:, None] + drift(N, kind, r)
    X = MU * et * np.exp(s_n * PI * H)[:, None]
    Y = BETA * X + rho * (et - E_ETA) + r.normal(0, SIG_U, (N, T))
    Z = (MU * E_ETA * np.exp(s_n * PI * H))[:, None] * np.ones((1, T))
    g = np.repeat(np.arange(N), T)
    W = np.ones((N * T, 1))
    y, x, z = (resid(v.ravel(), W) for v in (Y, X, Z))
    b2, se2 = cl_iv(y, x, z, g)
    xi1, xi2, S = rf_fs_cov(y, x, z, g)
    bu = unbiased_iv(xi1, xi2, S)
    ols = (x @ y) / (x @ x)
    crit = stats.f.ppf(0.95, 1, N - 1)
    k, v = ar_set(y, x, z, g, crit)
    cover_ar = (k == 'bounded' and v[0] <= BETA <= v[1]) or (k == 'union' and (BETA <= v[0] or BETA >= v[1])) or k == 'all'
    tcrit = stats.t.ppf(0.975, N - 1)
    return dict(OLS=ols, TSLS=b2, U=bu, cov_W=abs(b2 - BETA) <= tcrit * se2, cov_AR=cover_ar,
                unb_AR=k in ('union', 'all'), F=xi2 ** 2 / S[1, 1])

R = 2000
rows = []
for kind in ['empirical', 'AR1']:
    for strong in [True, False]:
        for rho in [0.9, 0.0]:
            for N in [15, 30, 60]:
                out = pd.DataFrame([one_rep(N, strong, rho, kind, rng) for _ in range(R)])
                row = dict(drift=kind, instr='strong' if strong else 'weak', rho=rho, N=N, F=out.F.median())
                for est in ['OLS', 'TSLS', 'U']:
                    e = out[est] - BETA
                    row['medbias_' + est] = e.median()
                    row['MAD_' + est] = e.abs().median()
                row['meanbias_U'] = (out.U - BETA).mean()
                row['cov_Wald_2SLS'] = out.cov_W.mean()
                row['cov_AR'] = out.cov_AR.mean()
                row['AR_unbounded'] = out.unb_AR.mean()
                row['MAD_U/MAD_2SLS'] = row['MAD_U'] / row['MAD_TSLS']
                rows.append(row)
                print(kind, row['instr'], rho, N, 'MAD U %.3f  2SLS %.3f  ratio %.2f' % (row['MAD_U'], row['MAD_TSLS'], row['MAD_U/MAD_2SLS']))
sim = pd.DataFrame(rows)
sim.to_csv(os.path.join(OUT, 'sign_restricted_sim.csv'), index=False)
""")

md("## 3. Tabla resumen")

code(r"""
cols = ['drift', 'instr', 'rho', 'N', 'F', 'medbias_TSLS', 'MAD_TSLS', 'medbias_U', 'MAD_U', 'MAD_U/MAD_2SLS',
        'cov_Wald_2SLS', 'cov_AR', 'AR_unbounded']
print(sim[cols].round(3).to_string(index=False))
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'notebooks/sign_restricted_iv_sim.ipynb')
print('ok')
