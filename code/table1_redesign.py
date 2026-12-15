"""Rediseno de la Tabla 1 (estudio factorial).

1. Debilidad calibrada: perturbaciones escaladas como s = C / sqrt(N)
   (local a cero en el numero de cultivos, Staiger y Stock 1997), con C
   elegido para un F parcial mediano objetivo (p. ej. 4 y 10). Se implementa
   con el DGP de Major_v2 (mismas semillas): strength='weak' y
   pi_mult = C * sqrt(T), de modo que s = pi_mult / sqrt(N T) = C / sqrt(N).
2. DDML-SIV con el instrumento SIMULADO desde el modelo (S trayectorias del
   estado latente por cultivo, sin usar Y ni X), en lugar de la red aprendida.
   Fila adicional: DDML-F, k-clase de Fuller(1) con cinco instrumentos
   construidos a partir del mismo instrumento simulado.
4. Anderson-Rubin calculado a nivel de cultivo, con deteccion EXACTA de
   conjuntos no acotados (limite b1 -> +-inf) y dos versiones:
   proyeccion (F_{2,N-2}, conservadora) y subvector (min sobre b0 contra
   F_{1,N-1}, Guggenberger, Kleibergen, Mavroeidis y Chen 2012).

Uso (desde la raiz del repo):
  python3 code/table1_redesign.py --first-stage linear --strength weak \
      --C 0.45 --n-units 40 --reps 500 --jobs 2 --out results/table1/x.csv
  --strength strong (C ignorado) reproduce los datos de la Tabla 1 actual.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import f as f_dist, skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402

BETA1 = M.BETA1_TRUE
T_DEFAULT = 50


# ----------------------------------------------------------------------
# Datos (identicos a Major_v2 para la misma semilla)
# ----------------------------------------------------------------------
def make_data(N, T, rho, first_stage, strength, C, seed, h_sd=0.5,
              eta_tv=0.1):
    pi_mult = 1.0 if strength == "strong" else C * np.sqrt(T)
    cfg = M.DGPConfig(N, T, rho, first_stage, "strong" if strength == "strong"
                      else "weak", eta_tv, h_sd, pi_mult, "split", seed=seed)
    d = M.simulate_panel(cfg)
    s = M.strength_scale(cfg.strength, N * T) * pi_mult
    half = M.Q_INSTR // 2
    piw = np.zeros(M.Q_INSTR)
    piw[:half] = np.sqrt(2.0)
    d.update(s=s, piw=piw, first_stage=first_stage, T=T)
    return d


def simulated_instrument(d, S, rng):
    """f0(J) = E[X | H, t] por simulacion: S draws del efecto persistente
    (ley skew-normal calibrada) por cultivo; la deriva tiene media cero.
    El factor exp(gamma W5) depende solo del tiempo; los demas controles son
    independientes de H y entran como constante (irrelevante para IV)."""
    H, W, s, piw = d["H"], d["W"], d["s"], d["piw"]
    if d["first_stage"] == "linear":
        shape = np.exp(H @ (M.PI_LIN * s * piw))
    else:
        shape = (1.0 + np.tanh(H @ (M.PI1_NL * s * piw))
                 * np.exp(H @ (M.PI2_NL * s * piw)))
    N = d["unit"].max() + 1
    eta_s = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=(N, S), random_state=rng).mean(1)
    return M.MU_MAX * eta_s[d["unit"]] * shape * np.exp(M.GAMMA_W * W[:, 4])


# ----------------------------------------------------------------------
# Anderson-Rubin a nivel de cultivo
# ----------------------------------------------------------------------
def _T2(a, c, b0):
    """Hotelling T^2 de s_i = a_i - b0 c_i (a, c: N x q). Vectorizado en b0."""
    b0 = np.atleast_1d(b0)
    m = a.shape[0]
    S = a[None, :, :] - b0[:, None, None] * c[None, :, :]      # nb x m x q
    mu = S.mean(1)
    R = S - mu[:, None, :]
    V = np.einsum("bij,bik->bjk", R, R) / (m - 1)
    det = V[:, 0, 0] * V[:, 1, 1] - V[:, 0, 1] ** 2
    det = np.where(det <= 0, 1e-300, det)
    q = (mu[:, 0] ** 2 * V[:, 1, 1] - 2 * mu[:, 0] * mu[:, 1] * V[:, 0, 1]
         + mu[:, 1] ** 2 * V[:, 0, 0]) / det
    return m * q


def _min_over(a, c, center, scale):
    """min_b0 T2(a - b0 c): rejilla ancha + refinamiento local (Brent)."""
    grid = center + scale * np.concatenate(
        [-np.logspace(3, -3, 60), [0.0], np.logspace(-3, 3, 60)])
    vals = _T2(a, c, grid)
    j = int(np.argmin(vals))
    lo, hi = grid[max(j - 1, 0)], grid[min(j + 1, len(grid) - 1)]
    if hi > lo:
        r = minimize_scalar(lambda x: _T2(a, c, x)[0], bounds=(lo, hi),
                            method="bounded", options=dict(xatol=1e-10))
        return min(float(r.fun), float(vals[j]))
    return float(vals[j])


def ar_sets(Zt, Dt, Yt, unit, theta, se, level=0.95):
    """Conjuntos AR para beta1: proyeccion y subvector. Devuelve cobertura,
    no acotado (exacto), longitud y rechazo de beta1 = 0, para ambos."""
    m = unit.max() + 1
    A = M.group_sums(Zt * Yt[:, None], unit)
    B0 = M.group_sums(Zt * Dt[:, [0]], unit)
    B1 = M.group_sums(Zt * Dt[:, [1]], unit)
    q = 2
    # escala T2: proyeccion ~ q(m-1)/(m-q) F_{q,m-q}; subvector ~ F_{1,m-1}
    crit = dict(proj=q * (m - 1) / (m - q) * f_dist.ppf(level, q, m - q),
                sub=f_dist.ppf(level, 1, m - 1))
    sc0 = max(abs(theta[0]), se[0], 1e-3)

    def prof(b1):
        return _min_over(A - B1 * b1, B0, theta[0], sc0)

    # limite b1 -> +-inf: s/b1 -> -(B1 + c B0), c = b0/b1 libre; T2 es
    # invariante a escala. Tambien la direccion pura B0 (c -> inf).
    lim = min(_min_over(B1, -B0, 0.0, 1.0), float(_T2(B0, 0 * B0, 0.0)[0]))
    out = {}
    p_true, p_zero = prof(BETA1), prof(0.0)
    for k in ("proj", "sub"):
        cr = crit[k]
        cov = float(p_true <= cr)
        unb = float(lim <= cr)
        rej0 = float(p_zero > cr)
        length = np.inf
        if not unb:
            # expandir la rejilla hasta que ambos extremos rechacen
            half = max(5.0, 20 * se[1])
            for _ in range(12):
                g = np.linspace(theta[1] - half, theta[1] + half, 401)
                acc = np.array([prof(b) <= cr for b in g])
                if not acc[0] and not acc[-1]:
                    length = acc.sum() * (g[1] - g[0])
                    break
                half *= 4
            else:
                length = np.nan
        out.update({"cov_ar_" + k: cov, "unb_ar_" + k: unb,
                    "len_ar_" + k: length, "rej0_ar_" + k: rej0})
    return out


# ----------------------------------------------------------------------
# DDML-SIV con instrumento simulado (+ DDML-F)
# ----------------------------------------------------------------------
def ddml_sim(d, f_inst, K=5, seed=0):
    n, unit = d["n"], d["unit"]
    rng = np.random.default_rng(seed)
    folds, K = M.unit_folds(unit, K, rng)
    Jl = np.column_stack([np.ones(n), d["H"]])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    Zx = np.zeros((n, 5))
    for k in range(K):
        te, tr = folds == k, folds != k
        p = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        f = f_inst[te]
        Zh = np.column_stack([1 - p, f * p])
        Zt[te] = Zh - Zh.mean(0)
        Zx[te] = np.column_stack([1 - p, f * p, f, p, f * (1 - p)])
        Zx[te] -= Zx[te].mean(0)
        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])
    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    V = M.iv_sandwich(Zt, Dt, Yt - Dt @ theta, unit)
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    def partial_F(dep, j):
        b = np.linalg.lstsq(Zt, dep, rcond=None)[0]
        Vb = M.iv_sandwich(Zt, Zt, dep - Zt @ b, unit)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf
    F_X, F_R = partial_F(Dt[:, 1], 1), partial_F(Dt[:, 0], 0)
    bF, sF = M.kclass_fuller(Zx, Dt, Yt, unit, "fuller1")
    return theta, se, Zt, Dt, Yt, F_X, F_R, (bF, sF)


def one_rep(args):
    r, a = args
    seed = a.seed0 + r
    d = make_data(a.n_units, a.t_periods, a.rho, a.first_stage, a.strength,
                  a.C, seed)
    unit = d["unit"]
    rows = []
    if not a.only_new:
        for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                         ("2SLS", M.fit_2sls)):
            b, s = fn(d, unit)
            rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                             cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                             len_wald=3.92 * s))
    f = simulated_instrument(d, a.S, np.random.default_rng(10_000 + seed))
    theta, se, Zt, Dt, Yt, F_X, F_R, (bF, sF) = ddml_sim(d, f, seed=seed)
    row = dict(rep=r, estimator="DDML-SIV (simulated)", beta1=theta[1],
               se=se[1], cov_wald=float(abs(theta[1] - BETA1) <= 1.96 * se[1]),
               len_wald=3.92 * se[1], F_X=F_X, F_R=F_R)
    row.update(ar_sets(Zt, Dt, Yt, unit, theta, se))
    rows.append(row)
    rows.append(dict(rep=r, estimator="DDML-F (simulated)", beta1=bF, se=sF,
                     cov_wald=float(abs(bF - BETA1) <= 1.96 * sF),
                     len_wald=3.92 * sF))
    for x in rows:
        x.update(first_stage=a.first_stage, strength=a.strength,
                 C=a.C if a.strength != "strong" else np.nan,
                 N=a.n_units, rho=a.rho)
    return rows


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--first-stage", choices=["linear", "nonlinear"],
                   required=True)
    p.add_argument("--strength", choices=["strong", "weak"], required=True)
    p.add_argument("--C", type=float, default=np.nan)
    p.add_argument("--n-units", type=int, default=40)
    p.add_argument("--t-periods", type=int, default=T_DEFAULT)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--S", type=int, default=200)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--only-new", action="store_true",
                   help="solo DDML-SIV/DDML-F simulados (OLS/2SLS ya existen)")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out)["rep"].unique())
    todo = [(r, a) for r in range(a.reps) if r not in done]

    def write(rows):
        pd.DataFrame(rows).to_csv(a.out, mode="a", index=False,
                                  header=not os.path.exists(a.out))
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for rows in pool.imap_unordered(one_rep, todo, chunksize=4):
                write(rows)
    else:
        for t in todo:
            write(one_rep(t))


if __name__ == "__main__":
    main()
