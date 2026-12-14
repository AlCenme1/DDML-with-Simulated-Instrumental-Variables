"""Escenarios adicionales para DDML-SIV frente a 2SLS.

Escenario 1 ("many"): muchas perturbaciones continuas asignadas por cultivo
    (K = 12, 24, 48) y pocos cultivos. 2SLS con las K perturbaciones crudas
    sufre el sesgo de muchos instrumentos (Bekker, 1994); los instrumentos
    construidos son siempre dos.
Escenario 3 ("humped"): mapa no monotono entre el medio y el crecimiento
    predicho (optimo interior, p. ej. inhibicion por sustrato u optimo
    osmotico). La primera etapa lineal de 2SLS es casi ortogonal al indice;
    la proyeccion del modelo mecanistico conserva la relevancia.

Ademas de DDML-SIV con primera etapa aprendida (red, como en Major_v2), se
evalua el instrumento SIMULADO desde el modelo (S trayectorias del estado
latente, sin usar Y ni X de los cultivos), bien especificado y mal
especificado (coeficientes del modelo perturbados).

Uso (desde la raiz del repo):
  python3 code/scenarios_extra.py --scenario many --K-instr 24 --n-units 40 \
      --reps 200 --jobs 2 --out results/scenarios/many_K24_N40.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402
import functools  # noqa: E402

# rejilla de Anderson-Rubin mas gruesa (121 x 61) para abaratar la grilla
M.ar_projection_ci = functools.partial(M.ar_projection_ci, n_b1=121, n_b0=61)

BETA1 = M.BETA1_TRUE


def simulate(N, T, rho, K, scenario, seed, h_sd=0.5, eta_tv=0.1,
             pi_lin=0.5, A_hump=1.0):
    """DGP del factorial con asignacion POR CULTIVO y K perturbaciones.
    Mitad crecimiento (piw), mitad regimen (kap)."""
    rng = np.random.default_rng(seed)
    n = N * T
    unit = np.repeat(np.arange(N), T)
    eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=N, random_state=rng)
    eta = np.repeat(eta_i, T).astype(float)
    phi = 0.7
    u = np.zeros((N, T))
    e = rng.normal(0, eta_tv * np.sqrt(1 - phi ** 2), size=(N, T))
    u[:, 0] = rng.normal(0, eta_tv, N)
    for t in range(1, T):
        u[:, t] = phi * u[:, t - 1] + e[:, t]
    eta = eta + u.ravel()

    Hc = rng.normal(0.0, h_sd, size=(N, K))      # asignado al inocular
    H = Hc[unit]

    W1 = rng.uniform(-0.15, 0.15, n)
    W2 = rng.binomial(1, 0.5, n).astype(float)
    W3 = rng.normal(0, 0.03, n)
    W4 = np.repeat(rng.normal(0, 0.05, N), T)
    t_idx = np.tile(np.arange(T), N).astype(float)
    W5 = (t_idx - t_idx.mean()) / t_idx.std()
    W = np.column_stack([W1, W2, W3, W4, W5])
    W = (W - W.mean(0)) / W.std(0)

    half = K // 2
    # la fuerza total de cada bloque no depende de K (varianza del indice fija)
    kap = np.zeros(K)
    kap[half:] = M.KAPPA_H * np.sqrt(2.0) * np.sqrt(6.0 / half)
    piw = np.zeros(K)
    piw[:half] = pi_lin * np.sqrt(2.0) * np.sqrt(6.0 / half)
    Theta = M.KAPPA0 + H @ kap + M.KAPPA_ETA * eta + rng.logistic(0, 1, n)
    I_plus = (Theta > 0).astype(float)
    gamma = np.full(M.P_CONTR, M.GAMMA_W)
    z = H @ piw
    if scenario == "many":
        shape = np.exp(z)
    elif scenario == "humped":
        shape = np.exp(-A_hump * z ** 2)
    else:
        raise ValueError(scenario)
    X = M.MU_MAX * eta * shape * np.exp(W @ gamma)
    g_eta = rho * (eta - eta.mean())
    Y = (M.BETA0_TRUE * (1 - I_plus) + BETA1 * X * I_plus
         + W @ np.full(M.P_CONTR, M.BETA2_TRUE) + g_eta
         + rng.normal(0, M.SIGMA_V, n))
    return dict(Y=Y, X=X, H=H, Hc=Hc, W=W, I_plus=I_plus, I_zero=1 - I_plus,
                unit=unit, n=n, piw=piw, A=A_hump, scenario=scenario)


def simulated_instrument(d, S, rng, misspec=0.0):
    """Instrumento simulado desde el modelo: para cada cultivo se propagan S
    trayectorias del estado latente (ley calibrada) dado el medio asignado,
    sin usar datos del cultivo. Con misspec>0 los coeficientes del modelo se
    perturban multiplicativamente (y la curvatura del optimo se subestima)."""
    piw, A = d["piw"].copy(), d["A"]
    if misspec > 0:
        piw = piw * (1.0 + misspec * rng.normal(size=piw.shape))
        A = A * (1.0 - misspec)
    z = d["Hc"] @ piw                                   # por cultivo
    shape = np.exp(z) if d["scenario"] == "many" else np.exp(-A * z ** 2)
    N = len(z)
    eta_s = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=(N, S), random_state=rng)
    xc = M.MU_MAX * shape * eta_s.mean(1)              # promedio de S trayectorias
    return xc[d["unit"]]


def ddml_with_instrument(d, f_inst, K=5, seed=0, groups=None, do_ar=True):
    """Score PLIV con instrumento construido (1-p, f*p); f dado (simulado)."""
    n = d["n"]
    rng = np.random.default_rng(seed)
    folds, K = M.unit_folds(d["unit"], K, rng)
    Jl = np.column_stack([np.ones(n), d["H"]])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    for k in range(K):
        te, tr = folds == k, folds != k
        p_te = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        Zh = np.column_stack([1 - p_te, f_inst[te] * p_te])
        Zt[te] = Zh - Zh.mean(0)
        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])
    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    e = Yt - Dt @ theta
    V = M.iv_sandwich(Zt, Dt, e, groups)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    b = np.linalg.lstsq(Zt, Dt[:, 1], rcond=None)[0]
    uu = Dt[:, 1] - Zt @ b
    Vb = M.iv_sandwich(Zt, Zt, uu, groups)
    F1 = float(b[1] ** 2 / Vb[1, 1]) if Vb[1, 1] > 0 else np.inf
    ar = (np.nan, np.nan, np.nan)
    if do_ar:
        ar = M.ar_projection_ci(Zt, Dt, Yt, theta, se, groups)
    return theta[1], se[1], ar, F1


def first_stage_F_2sls(d, groups):
    """F de la primera etapa de 2SLS para X*I+ sobre las K perturbaciones
    (Wald cluster sobre los coeficientes de H, dividido por K)."""
    Dx = d["X"] * d["I_plus"]
    Z = np.column_stack([np.ones(d["n"]), d["W"], d["H"]])
    b = np.linalg.lstsq(Z, Dx, rcond=None)[0]
    u = Dx - Z @ b
    V = M.iv_sandwich(Z, Z, u, groups)
    k0 = 1 + d["W"].shape[1]
    bb, VV = b[k0:], V[k0:, k0:]
    try:
        return float(bb @ np.linalg.pinv(VV) @ bb / len(bb))
    except Exception:
        return np.nan


def one_rep(args):
    r, a = args
    seed = a.seed0 + r
    d = simulate(a.n_units, a.t_periods, a.rho, a.K_instr, a.scenario, seed,
                 A_hump=a.A_hump)
    groups = d["unit"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls)):
        b, s = fn(d, groups)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s))
    rows[-1]["firstF"] = first_stage_F_2sls(d, groups)
    b, s, (cv, ln, _), (F1, _F1R), diags = M.fit_ddml_siv(
        d, K=5, seed=seed, groups=groups, do_ar=not a.no_ar)
    rows.append(dict(rep=r, estimator="DDML-SIV (learned)", beta1=b, se=s,
                     cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                     len_wald=3.92 * s, cov_ar=cv, len_ar=ln, firstF=F1,
                     used_net=np.mean([x["used_net"] for x in diags])))
    rng = np.random.default_rng(10_000 + seed)
    for nm, ms in (("DDML-SIV (simulated)", 0.0),
                   ("DDML-SIV (simulated, misspecified)", a.misspec)):
        f = simulated_instrument(d, a.S, rng, misspec=ms)
        b, s, (cv, ln, _), F1 = ddml_with_instrument(
            d, f, seed=seed, groups=groups, do_ar=not a.no_ar)
        rows.append(dict(rep=r, estimator=nm, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s, cov_ar=cv, len_ar=ln, firstF=F1))
    for x in rows:
        x.update(scenario=a.scenario, K_instr=a.K_instr, N=a.n_units,
                 rho=a.rho)
    return rows


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", choices=["many", "humped"], required=True)
    p.add_argument("--K-instr", type=int, default=12)
    p.add_argument("--n-units", type=int, default=40)
    p.add_argument("--t-periods", type=int, default=50)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--A-hump", type=float, default=1.0)
    p.add_argument("--S", type=int, default=200)
    p.add_argument("--misspec", type=float, default=0.3)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--no-ar", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = parse()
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
            for rows in pool.imap_unordered(one_rep, todo):
                write(rows)
    else:
        for t in todo:
            write(one_rep(t))


if __name__ == "__main__":
    main()
