"""Diseno de dos bloques frente a disenos de un solo bloque (Proposicion 2).

Mismo DGP factorial que Major_v2.simulate_panel (lineal o no lineal,
rho, deriva AR(1), controles), salvo los bloques de perturbaciones:
  two-block    : 6 perturbaciones desplazan el crecimiento dentro del regimen
                 y 6 desplazan el regimen (diseno 'split' de Major_v2);
  regime-only  : las 12 desplazan solo el regimen (suplementos no limitantes:
                 por holgura complementaria no mueven X dentro del regimen);
  growth-only  : las 12 desplazan solo el crecimiento (sustratos limitantes);
                 el regimen no depende del medio asignado.
La varianza de cada indice activo se mantiene (escala sqrt(12/6)).
Se usa el instrumento simulado y los conjuntos de Anderson-Rubin de
table1_redesign.

  python3 code/block_designs.py --design regime-only --first-stage linear \
      --n-units 40 --reps 500 --jobs 2 --out results/blocks/x.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402
import table1_redesign as T  # noqa: E402

BETA1 = M.BETA1_TRUE


def simulate(N, T_, rho, first_stage, design, seed, h_sd=0.5, eta_tv=0.1):
    rng = np.random.default_rng(seed)
    n = N * T_
    unit = np.repeat(np.arange(N), T_)
    eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=N, random_state=rng)
    eta = np.repeat(eta_i, T_).astype(float)
    phi = 0.7
    u = np.zeros((N, T_))
    e = rng.normal(0, eta_tv * np.sqrt(1 - phi ** 2), size=(N, T_))
    u[:, 0] = rng.normal(0, eta_tv, N)
    for t in range(1, T_):
        u[:, t] = phi * u[:, t - 1] + e[:, t]
    eta = eta + u.ravel()
    Q = M.Q_INSTR
    H = rng.normal(0.0, h_sd, size=(n, Q))
    W1 = rng.uniform(-0.15, 0.15, n)
    W2 = rng.binomial(1, 0.5, n).astype(float)
    W3 = rng.normal(0, 0.03, n)
    W4 = np.repeat(rng.normal(0, 0.05, N), T_)
    t_idx = np.tile(np.arange(T_), N).astype(float)
    W5 = (t_idx - t_idx.mean()) / t_idx.std()
    W = np.column_stack([W1, W2, W3, W4, W5])
    W = (W - W.mean(0)) / W.std(0)

    half = Q // 2
    kap, piw = np.zeros(Q), np.zeros(Q)
    if design == "two-block":
        kap[half:] = M.KAPPA_H * np.sqrt(2.0)
        piw[:half] = np.sqrt(2.0)
    elif design == "regime-only":
        kap[:] = M.KAPPA_H
    elif design == "growth-only":
        piw[:] = 1.0
    else:
        raise ValueError(design)
    Theta = M.KAPPA0 + H @ kap + M.KAPPA_ETA * eta + rng.logistic(0, 1, n)
    I_plus = (Theta > 0).astype(float)
    gamma = np.full(M.P_CONTR, M.GAMMA_W)
    s = 1.0
    if first_stage == "linear":
        X = M.MU_MAX * eta * np.exp(H @ (M.PI_LIN * s * piw) + W @ gamma)
    else:
        X = (M.MU_MAX * eta * (1.0 + np.tanh(H @ (M.PI1_NL * s * piw))
                               * np.exp(H @ (M.PI2_NL * s * piw)))
             * np.exp(W @ gamma))
    g_eta = rho * (eta - eta.mean())
    Y = (M.BETA0_TRUE * (1 - I_plus) + BETA1 * X * I_plus
         + W @ np.full(M.P_CONTR, M.BETA2_TRUE) + g_eta
         + rng.normal(0, M.SIGMA_V, n))
    return dict(Y=Y, X=X, H=H, W=W, I_plus=I_plus, I_zero=1 - I_plus,
                unit=unit, n=n, s=s, piw=piw, first_stage=first_stage, T=T_)


def one_rep(args):
    r, a = args
    seed = a.seed0 + r
    d = simulate(a.n_units, a.t_periods, a.rho, a.first_stage, a.design, seed)
    unit = d["unit"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("2SLS", M.fit_2sls)):
        b, s = fn(d, unit)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s))
    f = T.simulated_instrument(d, a.S, np.random.default_rng(10_000 + seed))
    try:
        theta, se, Zt, Dt, Yt, F_X, F_R, _ = T.ddml_sim(d, f, seed=seed)
        row = dict(rep=r, estimator="DDML-SIV (simulated)", beta1=theta[1],
                   se=se[1],
                   cov_wald=float(abs(theta[1] - BETA1) <= 1.96 * se[1]),
                   len_wald=3.92 * se[1], F_X=F_X, F_R=F_R,
                   sv_min=float(np.linalg.svd(Zt.T @ Dt / len(Yt),
                                              compute_uv=False)[-1]))
        row.update(T.ar_sets(Zt, Dt, Yt, unit, theta, se))
    except np.linalg.LinAlgError:
        row = dict(rep=r, estimator="DDML-SIV (simulated)", beta1=np.nan,
                   se=np.nan, cov_wald=np.nan, len_wald=np.nan)
    rows.append(row)
    if a.learned:
        import table1_net as TN
        try:
            o = TN.ddml(d, f, True, seed=seed)
            th, se_ = o["theta"], o["se"]
            row = dict(rep=r, estimator="DDML-SIV, learned", beta1=th[1],
                       se=se_[1],
                       cov_wald=float(abs(th[1] - BETA1) <= 1.96 * se_[1]),
                       len_wald=3.92 * se_[1], F_X=o["F_X"], F_R=o["F_R"],
                       used_net=o["used_net"])
            row.update(T.ar_sets(o["Zt"], o["Dt"], o["Yt"], unit, th, se_))
        except np.linalg.LinAlgError:
            row = dict(rep=r, estimator="DDML-SIV, learned", beta1=np.nan,
                       se=np.nan, cov_wald=np.nan, len_wald=np.nan)
        rows.append(row)
    for x in rows:
        x.update(design=a.design, first_stage=a.first_stage, N=a.n_units,
                 rho=a.rho)
    return rows


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--design", choices=["two-block", "regime-only",
                                        "growth-only"], required=True)
    p.add_argument("--first-stage", choices=["linear", "nonlinear"],
                   default="linear")
    p.add_argument("--n-units", type=int, default=40)
    p.add_argument("--t-periods", type=int, default=50)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--S", type=int, default=200)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--learned", action="store_true",
                   help="anade DDML-SIV con la red de la Seccion 3.2")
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
