"""Tabla 1 con la primera etapa del manuscrito (Seccion 3.2, Teorema 1).

DDML-SIV tal como se define: el instrumento simulado X^cond (promedio de S
trayectorias del modelo, sin usar datos del cultivo) se suaviza, dentro de
cada fold de cross-fitting, con la red ReLU de la Ec. (ERM) (penalizacion
Ridge adaptativa, early stopping y alternativa lineal si esta valida mejor),
con entradas J_it = (H*_it, t/T). Se compara con el instrumento simulado sin
suavizar, para S = 1 y S = 200, y se mide el error L2 fuera de fold de la
primera etapa respecto de f0(J) = E[X | J] exacto.

Filas nuevas (comparadores pedidos por un revisor):
  * 2SLS, simulated   : 2SLS con el instrumento simulado (S = 200), sin
                        cross-fitting ni aprendizaje (aisla la maquinaria DML).
  * LIML / Fuller(1)  : k-clase con las doce perturbaciones crudas (rival
                        justo de 2SLS con muchos instrumentos debiles).

Mismos datos y semillas que table1_redesign.py: OLS, FE-OLS, 2SLS y la fila
'DDML-SIV, raw S=200' reproducen exactamente los resultados anteriores.

Uso (desde la raiz del repo):
  python3 code/table1_net.py --first-stage linear --strength weak --C 0.55 \
      --n-units 40 --reps 500 --jobs 2 --out results/table1_net/x.csv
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
import fast_net as FN  # noqa: E402

BETA1 = M.BETA1_TRUE
E_ETA = float(skewnorm.mean(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA))


def f0_exact(d):
    """E[X | H, t] exacto del proceso generador (S -> infinito)."""
    H, W, s, piw = d["H"], d["W"], d["s"], d["piw"]
    if d["first_stage"] == "linear":
        shape = np.exp(H @ (M.PI_LIN * s * piw))
    else:
        shape = (1.0 + np.tanh(H @ (M.PI1_NL * s * piw))
                 * np.exp(H @ (M.PI2_NL * s * piw)))
    return M.MU_MAX * E_ETA * shape * np.exp(M.GAMMA_W * W[:, 4])


def first_stage_inputs(d):
    T_ = d["T"]
    t = (np.arange(d["n"]) % T_) / T_
    return np.column_stack([d["H"], t])


def ddml(d, xcond, learned, K=5, seed=0, epochs=250):
    """DDML-SIV con cross-fitting por cultivo. Si learned, el instrumento
    del fold k es la red ajustada a (J, X^cond) en los otros folds."""
    n, unit = d["n"], d["unit"]
    rng = np.random.default_rng(seed)          # mismos folds que ddml_sim
    folds, K = M.unit_folds(unit, K, rng)
    Jl = np.column_stack([np.ones(n), d["H"]])
    Jnet = first_stage_inputs(d)
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    Zx = np.zeros((n, 5))
    fhat = np.zeros(n)
    used = []
    for k in range(K):
        te, tr = folds == k, folds != k
        p = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        if learned:
            pred, dg = FN.fit_first_stage(Jnet[tr], xcond[tr], epochs=epochs,
                                          seed=seed + 101 * k)
            f = pred(Jnet[te])
            used.append(dg["used_net"])
        else:
            f = xcond[te]
        fhat[te] = f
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
    return dict(theta=theta, se=se, Zt=Zt, Dt=Dt, Yt=Yt, F_X=F_X, F_R=F_R,
                fuller=(bF, sF), fhat=fhat,
                used_net=float(np.mean(used)) if used else np.nan)


def full_sample_iv(d, xcond):
    """2SLS con el instrumento simulado, sin cross-fitting; y k-clase
    (LIML, Fuller(1)) con las perturbaciones crudas."""
    n, unit = d["n"], d["unit"]
    Jl = np.column_stack([np.ones(n), d["H"]])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Yt = d["Y"] - M.ridge_fit_predict(PW, d["Y"], PW)
    Dt = D - M.ridge_fit_predict(PW, D, PW)
    p = M.logistic_fit_predict(Jl, d["I_plus"], Jl)
    Z = np.column_stack([1 - p, xcond * p])
    Z -= Z.mean(0)
    th = np.linalg.solve(Z.T @ Dt, Z.T @ Yt)
    V = M.iv_sandwich(Z, Dt, Yt - Dt @ th, unit)
    out = {"2SLS, simulated": (th[1], float(np.sqrt(max(V[1, 1], 0))))}
    Hc = d["H"] - d["H"].mean(0)
    for kind, name in (("liml", "LIML, raw"), ("fuller1", "Fuller, raw")):
        out[name] = M.kclass_fuller(Hc, Dt, Yt, unit, kind)
    return out


def wald(b, s):
    return dict(beta1=b, se=s, cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                len_wald=3.92 * s)


def one_rep(args):
    r, a = args
    seed = a.seed0 + r
    d = T.make_data(a.n_units, a.t_periods, a.rho, a.first_stage, a.strength,
                    a.C, seed)
    unit = d["unit"]
    f0 = f0_exact(d)
    sd0 = float(np.std(f0))
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls)):
        rows.append(dict(rep=r, estimator=name, **wald(*fn(d, unit))))
    x200 = T.simulated_instrument(d, 200, np.random.default_rng(10_000 + seed))
    x1 = T.simulated_instrument(d, 1, np.random.default_rng(20_000 + seed))
    for name, bs in full_sample_iv(d, x200).items():
        rows.append(dict(rep=r, estimator=name, **wald(*bs)))
    for S, xc in ((200, x200), (1, x1)):
        for learned in (True, False):
            o = ddml(d, xc, learned, seed=seed, epochs=a.epochs)
            lab = "DDML-SIV, %s S=%d" % ("learned" if learned else "raw", S)
            row = dict(rep=r, estimator=lab,
                       **wald(o["theta"][1], o["se"][1]),
                       F_X=o["F_X"], F_R=o["F_R"], used_net=o["used_net"],
                       fs_rel_err=float(np.sqrt(np.mean((o["fhat"] - f0) ** 2)))
                       / sd0)
            if learned and S == 200:     # AR solo para el estimador principal
                row.update(T.ar_sets(o["Zt"], o["Dt"], o["Yt"], unit,
                                     o["theta"], o["se"]))
            rows.append(row)
            if S == 200:
                lab = "DDML-F, %s S=200" % ("learned" if learned else "raw")
                rows.append(dict(rep=r, estimator=lab, **wald(*o["fuller"])))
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
    p.add_argument("--t-periods", type=int, default=50)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--reps", type=int, default=500)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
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
            for rows in pool.imap_unordered(one_rep, todo, chunksize=2):
                write(rows)
    else:
        for t in todo:
            write(one_rep(t))


if __name__ == "__main__":
    main()
