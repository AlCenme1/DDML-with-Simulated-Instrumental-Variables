"""Diseno calibrado (Tabla 2) con la primera etapa del manuscrito.

Mismos datos y semillas que plasmode_ddml_siv.py (OLS, FE-OLS y 2SLS
coinciden). Cambia DDML-SIV:
  * el instrumento es SIMULADO desde el modelo: S trayectorias del efecto
    persistente (ley skew-normal calibrada) por cultivo, con la condicion de
    medio asignada y el perfil temporal exp(gamma W5); la deriva tiene media
    cero y no se simula. No usa X, Y ni los controles del cultivo;
  * la primera etapa es la red de la Ec. (ERM) ajustada a (J, X^cond) con
    J = (H*, t/T) en los cultivos de entrenamiento de cada fold
    ('learned'); 'raw' usa X^cond sin suavizar;
  * el conjunto de Anderson-Rubin se calcula a nivel de cultivo con no
    acotacion exacta (proyeccion y subvector), como en table1_redesign.py.

Uso (desde la raiz del repo):
  python3 code/plasmode_net.py --drift empirical --n-units 15 --reps 200 \
      --jobs 2 --out results/plasmode_net/emp_n15.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402
import plasmode_ddml_siv as P  # noqa: E402
import table1_redesign as T  # noqa: E402
import fast_net as FN  # noqa: E402

DRIFT = "data/plate/drift_empirical_plate_16-23oct.csv"


def simulated_instrument(d, S, rng, s=1.0):
    N = d["unit"].max() + 1
    eta_s = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=(N, S), random_state=rng).mean(1)
    HX = d["H"][:, 0]
    return (M.MU_MAX * eta_s[d["unit"]] * np.exp(s * P.PI_YE * HX)
            * np.exp(M.GAMMA_W * d["W"][:, 4]))


def ddml(d, xcond, learned, K=5, seed=0, epochs=250):
    n, unit = d["n"], d["unit"]
    rng = np.random.default_rng(seed)               # mismos folds que antes
    folds, K = M.unit_folds(unit, K, rng)
    Jl = np.column_stack([np.ones(n), d["H"]])
    Jnet = np.column_stack([d["H"], (np.arange(n) % P.T_PERIODS) / P.T_PERIODS])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    used = []
    for k in range(K):
        te, tr = folds == k, folds != k
        p_tr = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[tr])
        p_te = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        if learned:
            pred, dg = FN.fit_first_stage(Jnet[tr], xcond[tr], epochs=epochs,
                                          seed=seed + 101 * k)
            f_tr, f_te = pred(Jnet[tr]), pred(Jnet[te])
            used.append(dg["used_net"])
        else:
            f_tr, f_te = xcond[tr], xcond[te]
        Z_te = np.column_stack([1 - p_te, f_te * p_te])
        Z_tr = np.column_stack([1 - p_tr, f_tr * p_tr])
        Zt[te] = Z_te - Z_tr.mean(0)
        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])
    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    V = M.iv_sandwich(Zt, Dt, Yt - Dt @ theta, unit)
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    def partial_F(dep, j):
        b = np.linalg.lstsq(Zt, dep, rcond=None)[0]
        Vb = M.iv_sandwich(Zt, Zt, dep - Zt @ b, unit)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf
    return dict(theta=theta, se=se, Zt=Zt, Dt=Dt, Yt=Yt,
                F_X=partial_F(Dt[:, 1], 1), F_R=partial_F(Dt[:, 0], 0),
                used_net=float(np.mean(used)) if used else np.nan)


def one_rep(args):
    r, a, drift_mat = args
    seed = a.seed0 + r
    d = P.simulate_calibrated(a.n_units, a.rho, a.strength, a.drift,
                              drift_mat, seed)
    sN = 1.0 if a.strength == "strong" else 1.0 / np.sqrt(d["n"])
    unit = d["unit"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls)):
        b, s = fn(d, unit)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - M.BETA1_TRUE) <= 1.96 * s),
                         len_wald=3.92 * s))
    xc = simulated_instrument(d, a.S, np.random.default_rng(30_000 + seed), sN)
    for learned in (True, False):
        o = ddml(d, xc, learned, K=a.K, seed=seed, epochs=a.epochs)
        b, s = o["theta"][1], o["se"][1]
        row = dict(rep=r, estimator="DDML-SIV, %s" % (
            "learned" if learned else "raw"), beta1=b, se=s,
            cov_wald=float(abs(b - M.BETA1_TRUE) <= 1.96 * s),
            len_wald=3.92 * s, F_X=o["F_X"], F_R=o["F_R"],
            used_net=o["used_net"])
        row.update(T.ar_sets(o["Zt"], o["Dt"], o["Yt"], unit, o["theta"],
                             o["se"]))
        rows.append(row)
    for x in rows:
        x.update(drift=a.drift, N=a.n_units, rho=a.rho, strength=a.strength)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--drift", choices=["empirical", "ar1"], default="empirical")
    p.add_argument("--n-units", type=int, default=15)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--strength", choices=["strong", "weak"], default="strong")
    p.add_argument("--S", type=int, default=200)
    p.add_argument("--reps", type=int, default=200)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--seed0", type=int, default=20261014)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    drift_mat = (pd.read_csv(DRIFT, index_col=0).values
                 if a.drift == "empirical" else None)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out)["rep"].unique())
    todo = [(i, a, drift_mat) for i in range(a.reps) if i not in done]

    def write(rows):
        pd.DataFrame(rows).to_csv(a.out, mode="a", index=False,
                                  header=not os.path.exists(a.out))
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for rows in pool.imap_unordered(one_rep, todo, chunksize=2):
                write(rows)
    else:
        for t in todo:
            write(one_rep(t))


if __name__ == "__main__":
    main()
