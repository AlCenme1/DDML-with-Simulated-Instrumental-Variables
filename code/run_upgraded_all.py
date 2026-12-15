"""Run all upgraded Monte Carlo, Plasmode (50-well), and Payoff simulations.

Key upgrades:
1. Table 1 (factorial): adds Fuller-raw (Fuller(1) on raw H), sim-exact
   (both p_cond and m_plus_cond simulated from S=200 draws), DDML-F (sim-exact),
   and misspecified simulator (30% parameter error + wrong normal latent law).
2. Table 2 (plasmode): uses the actual 50-well calibration plate
   (data/plate/drift_empirical_plate_16-23oct.csv, sd=0.0508), R=500 reps,
   exact subvector AR sets, Fuller-raw, DDML-SIV (simulated), DDML-F (simulated),
   and DDML-SIV (misspecified).
3. Table 3 (scenarios humped & many): adds Fuller-raw and DDML-SIV (surrogate)
   trained on N_emu=1000 synthetic medium design points with S=20 draws
   (directly exercising Eq. 6 and Theorem 1), plus sim-exact and misspecified.
"""
import os
import sys
import time
from multiprocessing import Pool

# Force single-threaded BLAS per worker before importing numpy/scipy
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402
import table1_redesign as T1  # noqa: E402
import scenarios_extra as SE  # noqa: E402
import plasmode_ddml_siv as PM  # noqa: E402

BETA1 = M.BETA1_TRUE


def _draw_ar1_paths(N, T, S, rng, phi=0.7, sd=0.1):
    if sd <= 0:
        return np.zeros((N * T, S))
    a = np.zeros((N, T, S))
    a[:, 0, :] = rng.normal(0.0, sd, size=(N, S))
    sig_e = sd * np.sqrt(1.0 - phi ** 2)
    e = rng.normal(0.0, sig_e, size=(N, T, S))
    for t in range(1, T):
        a[:, t, :] = phi * a[:, t - 1, :] + e[:, t, :]
    return a.reshape(N * T, S)


def kclass_fuller_fast(Zinst, Dt, Yt, groups, kind="fuller1", alpha=1.0):
    """Exact Fuller(1) k-class without allocating an n x n projection matrix."""
    n, L = Zinst.shape
    pinvZ = np.linalg.pinv(Zinst.T @ Zinst)
    Wm = np.column_stack([Yt, Dt])
    PZWm = Zinst @ (pinvZ @ (Zinst.T @ Wm))
    Dh = PZWm[:, 1:]
    if kind == "2sls":
        k = 1.0
    else:
        MZ = Wm - PZWm
        k = float(np.min(np.real(np.linalg.eigvals(
            np.linalg.solve(MZ.T @ Wm, Wm.T @ Wm)))))
        if kind == "fuller1":
            k -= alpha / (n - L - 1)
    Dk = (1.0 - k) * Dt + k * Dh
    b = np.linalg.solve(Dk.T @ Dt, Dk.T @ Yt)
    V = M.iv_sandwich(Dk, Dt, Yt - Dt @ b, groups)
    return b[1], float(np.sqrt(max(V[1, 1], 0.0)))


def fit_fuller_raw(d, unit):
    """Fuller(1) k-class estimator on raw perturbations H, residualized on W."""
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Dt = D - M.ridge_fit_predict(PW, D, PW)
    Yt = d["Y"] - M.ridge_fit_predict(PW, d["Y"], PW)
    Ht = d["H"] - M.ridge_fit_predict(PW, d["H"], PW)
    b, se = kclass_fuller_fast(Ht, Dt, Yt, unit, "fuller1")
    return float(b), float(se)


def sim_moments_t1(d, S, rng, misspec=0.0, phi=0.7, eta_tv=0.1):
    H, W, s, piw = d["H"], d["W"], d["s"], d["piw"]
    N = int(d["unit"].max()) + 1
    T = len(W) // N
    half = M.Q_INSTR // 2
    kap = np.zeros(M.Q_INSTR)
    kap[half:] = M.KAPPA_H * np.sqrt(2.0)

    piw_u = piw.copy()
    kap_u = kap.copy()
    if misspec > 0:
        piw_u = piw_u * (1.0 + misspec * rng.normal(size=piw_u.shape))
        kap_u = kap_u * (1.0 + misspec * rng.normal(size=kap_u.shape))

    if d["first_stage"] == "linear":
        shape = np.exp(H @ (M.PI_LIN * s * piw_u))
    else:
        shape = (1.0 + np.tanh(H @ (M.PI1_NL * s * piw_u))
                 * np.exp(H @ (M.PI2_NL * s * piw_u)))
    time_factor = np.exp(M.GAMMA_W * W[:, 4])

    if misspec > 0:
        # Wrong symmetric normal law instead of skew-normal
        eta_i = rng.normal(0.931, 0.173, size=(N, S))
    else:
        eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                             size=(N, S), random_state=rng)
    a_it = _draw_ar1_paths(N, T, S, rng, phi=phi, sd=eta_tv)
    eta_s = eta_i[d["unit"], :] + a_it

    X_s = (M.MU_MAX * shape[:, None] * time_factor[:, None]) * eta_s
    p_s = expit((M.KAPPA0 + (H @ kap_u))[:, None] + M.KAPPA_ETA * eta_s)
    return X_s.mean(1), p_s.mean(1), (X_s * p_s).mean(1)


def sim_moments_pm(d, S, rng, strength="strong", misspec=0.0, drift_sd=0.0508):
    H, W = d["H"], d["W"]
    N = int(d["unit"].max()) + 1
    T = len(W) // N
    s = 1.0 if strength == "strong" else 1.0 / np.sqrt(N * T)
    HX, HR = H[:, 0], H[:, 1:]

    pi_ye = PM.PI_YE
    kap_sup = np.full(2, PM.KAPPA_SUP)
    if misspec > 0:
        pi_ye = pi_ye * (1.0 + misspec * rng.normal())
        kap_sup = kap_sup * (1.0 + misspec * rng.normal(size=2))

    shape = np.exp(s * pi_ye * HX)
    time_factor = np.exp(M.GAMMA_W * W[:, 4])

    if misspec > 0:
        eta_i = rng.normal(0.931, 0.173, size=(N, S))
    else:
        eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                             size=(N, S), random_state=rng)
    a_it = rng.normal(0.0, drift_sd, size=(N * T, S))
    eta_s = eta_i[d["unit"], :] + a_it

    X_s = (M.MU_MAX * shape[:, None] * time_factor[:, None]) * eta_s
    p_s = expit((M.KAPPA0 + (HR @ kap_sup))[:, None] + M.KAPPA_ETA * eta_s)
    return X_s.mean(1), p_s.mean(1), (X_s * p_s).mean(1)


def sim_moments_sc(d, S, rng, misspec=0.0, phi=0.7, eta_tv=0.1):
    H, W = d["H"], d["W"]
    N = int(d["unit"].max()) + 1
    T = len(W) // N
    K = H.shape[1]
    half = K // 2

    piw = d["piw"].copy()
    kap = np.zeros(K)
    kap[half:] = M.KAPPA_H * np.sqrt(2.0) * np.sqrt(6.0 / half)
    A = d["A"]
    if misspec > 0:
        piw = piw * (1.0 + misspec * rng.normal(size=piw.shape))
        kap = kap * (1.0 + misspec * rng.normal(size=kap.shape))
        A = A * (1.0 - misspec)

    z = H @ piw
    shape = np.exp(z) if d["scenario"] == "many" else np.exp(-A * z ** 2)
    time_factor = np.exp(M.GAMMA_W * W[:, 4])

    if misspec > 0:
        eta_i = rng.normal(0.931, 0.173, size=(N, S))
    else:
        eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                             size=(N, S), random_state=rng)
    a_it = _draw_ar1_paths(N, T, S, rng, phi=phi, sd=eta_tv)
    eta_s = eta_i[d["unit"], :] + a_it

    X_s = (M.MU_MAX * shape[:, None] * time_factor[:, None]) * eta_s
    p_s = expit((M.KAPPA0 + (H @ kap))[:, None] + M.KAPPA_ETA * eta_s)
    return X_s.mean(1), p_s.mean(1), (X_s * p_s).mean(1)


def ddml_eval(d, f_c, p_c, m_c, K=5, seed=0):
    """Cross-fitted PLIV + Fuller(1) + exact AR sets from simulated moments."""
    n, unit = d["n"], d["unit"]
    rng = np.random.default_rng(seed)
    folds, K = M.unit_folds(unit, K, rng)
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]

    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    Zx = np.zeros((n, 5))
    for k in range(K):
        te, tr = folds == k, folds != k
        Z_tr = np.column_stack([1.0 - p_c[tr], m_c[tr]])
        Z_te = np.column_stack([1.0 - p_c[te], m_c[te]])
        Zt[te] = Z_te - Z_tr.mean(0)

        Zx_tr = np.column_stack([1.0 - p_c[tr], m_c[tr], f_c[tr], p_c[tr],
                                 f_c[tr] * (1.0 - p_c[tr])])
        Zx_te = np.column_stack([1.0 - p_c[te], m_c[te], f_c[te], p_c[te],
                                 f_c[te] * (1.0 - p_c[te])])
        Zx[te] = Zx_te - Zx_tr.mean(0)

        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])

    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    V = M.iv_sandwich(Zt, Dt, Yt - Dt @ theta, unit)
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    def partial_F(dep, j):
        b = np.linalg.lstsq(Zt, dep, rcond=None)[0]
        Vb = M.iv_sandwich(Zt, Zt, dep - Zt @ b, unit)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf

    FX, FR = partial_F(Dt[:, 1], 1), partial_F(Dt[:, 0], 0)
    bF, sF = kclass_fuller_fast(Zx, Dt, Yt, unit, "fuller1")
    ar = fast_ar_sets(Zt, Dt, Yt, unit, theta, se)
    return dict(b=float(theta[1]), se=float(se[1]), bF=float(bF), sF=float(sF),
                FX=FX, FR=FR, ar=ar)


def _min_over_vec(A, B1, B0, b1_grid, center, scale):
    """Vectorized min_{b0} T^2(A - b1*B1 - b0*B0) over a grid of b1 values."""
    m = A.shape[0]
    b0_grid = center + scale * np.concatenate(
        [-np.logspace(3, -3, 45), [0.0], np.logspace(-3, 3, 45)])
    # A_b1: (nb1, m, 2)
    A_b1 = A[None, :, :] - b1_grid[:, None, None] * B1[None, :, :]
    # Evaluate in chunks of b1 to keep memory tiny
    out = np.empty(len(b1_grid))
    for i0 in range(0, len(b1_grid), 50):
        Ab = A_b1[i0:i0 + 50]
        # S: (chunk, nb0, m, 2)
        S = Ab[:, None, :, :] - b0_grid[None, :, None, None] * B0[None, None, :, :]
        mu = S.mean(2)
        R = S - mu[:, :, None, :]
        V = np.einsum("cbmi,cbmj->cbij", R, R) / (m - 1)
        det = V[:, :, 0, 0] * V[:, :, 1, 1] - V[:, :, 0, 1] ** 2
        det = np.where(det <= 0, 1e-300, det)
        q = (mu[:, :, 0] ** 2 * V[:, :, 1, 1]
             - 2.0 * mu[:, :, 0] * mu[:, :, 1] * V[:, :, 0, 1]
             + mu[:, :, 1] ** 2 * V[:, :, 0, 0]) / det
        out[i0:i0 + 50] = (m * q).min(axis=1)
    return out


def fast_ar_sets(Zt, Dt, Yt, unit, theta, se, level=0.95):
    """Exact coverage/unboundedness via _min_over + fast vectorized length."""
    from scipy.stats import f as f_dist
    m = int(unit.max()) + 1
    A = M.group_sums(Zt * Yt[:, None], unit)
    B0 = M.group_sums(Zt * Dt[:, [0]], unit)
    B1 = M.group_sums(Zt * Dt[:, [1]], unit)
    q = 2
    crit = dict(proj=q * (m - 1) / (m - q) * f_dist.ppf(level, q, m - q),
                sub=f_dist.ppf(level, 1, m - 1))
    sc0 = max(abs(theta[0]), se[0], 1e-3)

    p_true = T1._min_over(A - B1 * BETA1, B0, theta[0], sc0)
    p_zero = T1._min_over(A, B0, theta[0], sc0)
    lim = min(T1._min_over(B1, -B0, 0.0, 1.0), float(T1._T2(B0, 0 * B0, 0.0)[0]))

    out = {}
    need_len = [k for k in ("proj", "sub") if not (lim <= crit[k])]
    cache_g, cache_p = None, None
    if need_len:
        half = max(5.0, 20.0 * se[1])
        max_cr = max(crit[k] for k in need_len)
        for _ in range(10):
            g = np.linspace(theta[1] - half, theta[1] + half, 241)
            pv = _min_over_vec(A, B1, B0, g, theta[0], sc0)
            if pv[0] > max_cr and pv[-1] > max_cr:
                cache_g, cache_p = g, pv
                break
            half *= 4.0

    for k in ("proj", "sub"):
        cr = crit[k]
        cov = float(p_true <= cr)
        unb = float(lim <= cr)
        rej0 = float(p_zero > cr)
        length = np.inf
        if not unb:
            if cache_g is not None:
                acc = cache_p <= cr
                length = float(acc.sum() * (cache_g[1] - cache_g[0]))
            else:
                length = np.nan
        out.update({"cov_ar_" + k: cov, "unb_ar_" + k: unb,
                    "len_ar_" + k: length, "rej0_ar_" + k: rej0})
    return out


# ----------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------
def worker_t1(args):
    r, N, fs, st, C, rho, S = args
    seed = r
    d = T1.make_data(N, 50, rho, fs, st, C, seed)
    unit, n = d["unit"], d["n"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls), ("Fuller-raw", fit_fuller_raw)):
        b, s = fn(d, unit)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s))

    # 1) Exact unsmoothed simulated instrument matching table1_redesign.py
    f_sim = T1.simulated_instrument(d, S, np.random.default_rng(10_000 + seed))
    # 2) Misspecified simulator (30% parameter perturbation + symmetric normal eta law)
    rng_m = np.random.default_rng(20_000 + seed)
    piw_m = d["piw"] * (1.0 + 0.3 * rng_m.normal(size=d["piw"].shape))
    if fs == "linear":
        shape_m = np.exp(d["H"] @ (M.PI_LIN * d["s"] * piw_m))
    else:
        shape_m = (1.0 + np.tanh(d["H"] @ (M.PI1_NL * d["s"] * piw_m))
                   * np.exp(d["H"] @ (M.PI2_NL * d["s"] * piw_m)))
    eta_m = rng_m.normal(0.931, 0.173, size=(N, S)).mean(1)
    f_mis = M.MU_MAX * eta_m[unit] * shape_m * np.exp(M.GAMMA_W * d["W"][:, 4])

    rng = np.random.default_rng(seed)
    folds, K = M.unit_folds(unit, 5, rng)
    Jl = np.column_stack([np.ones(n), d["H"]])
    Jmat = np.column_stack([d["H"], d["W"][:, 4]])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    hid = int(max(4, round((N * 50 * (K - 1) / K) ** 0.4)))

    Zr = np.zeros((n, 2))
    Zs = np.zeros((n, 2))
    Zm = np.zeros((n, 2))
    Dt = np.zeros((n, 2))
    Yt = np.zeros(n)
    used_s, used_m = [], []
    for k in range(K):
        te, tr = folds == k, folds != k
        p = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        Zh_r = np.column_stack([1.0 - p, f_sim[te] * p])
        Zr[te] = Zh_r - Zh_r.mean(0)

        p_s, d_s = fit_first_stage_fast(Jmat[tr], f_sim[tr], hidden=hid, epochs=120,
                                        seed=seed * 10 + k)
        fs_hat = p_s(Jmat[te])
        Zh_s = np.column_stack([1.0 - p, fs_hat * p])
        Zs[te] = Zh_s - Zh_s.mean(0)
        used_s.append(d_s["used_net"])

        p_m, d_m = fit_first_stage_fast(Jmat[tr], f_mis[tr], hidden=hid, epochs=120,
                                        seed=seed * 10 + k)
        fm_hat = p_m(Jmat[te])
        Zh_m = np.column_stack([1.0 - p, fm_hat * p])
        Zm[te] = Zh_m - Zh_m.mean(0)
        used_m.append(d_m["used_net"])

        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])

    def _pF(Zmat, dep, j):
        b = np.linalg.lstsq(Zmat, dep, rcond=None)[0]
        Vb = M.iv_sandwich(Zmat, Zmat, dep - Zmat @ b, unit)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf

    for est_name, Zmat, unet in (
        ("DDML-SIV (raw-sim)", Zr, np.nan),
        ("DDML-SIV (Eq6)", Zs, float(np.mean(used_s))),
        ("DDML-SIV (mis-Eq6)", Zm, float(np.mean(used_m))),
    ):
        th = np.linalg.solve(Zmat.T @ Dt, Zmat.T @ Yt)
        V = M.iv_sandwich(Zmat, Dt, Yt - Dt @ th, unit)
        se = np.sqrt(np.clip(np.diag(V), 0, None))
        ar = fast_ar_sets(Zmat, Dt, Yt, unit, th, se)
        row = dict(rep=r, estimator=est_name, beta1=float(th[1]), se=float(se[1]),
                   cov_wald=float(abs(th[1] - BETA1) <= 1.96 * se[1]),
                   len_wald=3.92 * float(se[1]),
                   F_X=_pF(Zmat, Dt[:, 1], 1), F_R=_pF(Zmat, Dt[:, 0], 0),
                   used_net=unet)
        row.update(ar)
        rows.append(row)

    for x in rows:
        x.update(first_stage=fs, strength=st, C=C, N=N, rho=rho)
    return rows


def worker_pm(args):
    r, N, drift_kind, drift_mat, rho, st, S = args
    seed = 20261014 + r
    d = PM.simulate_calibrated(N, rho, st, drift_kind, drift_mat, seed)
    unit = d["unit"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls), ("Fuller-raw", fit_fuller_raw)):
        b, s = fn(d, unit)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s))

    drift_sd = 0.0508 if drift_kind == "empirical" else 0.1
    for tag, ms in (("simulated", 0.0), ("misspecified", 0.3)):
        rng_s = np.random.default_rng((10_000 if ms == 0 else 20_000) + seed)
        f_c, p_c, m_c = sim_moments_pm(d, S, rng_s, strength=st, misspec=ms,
                                       drift_sd=drift_sd)
        res = ddml_eval(d, f_c, p_c, m_c, seed=seed)
        row = dict(rep=r, estimator=f"DDML-SIV ({tag})", beta1=res["b"],
                   se=res["se"],
                   cov_wald=float(abs(res["b"] - BETA1) <= 1.96 * res["se"]),
                   len_wald=3.92 * res["se"], F_X=res["FX"], F_R=res["FR"])
        row.update(res["ar"])
        rows.append(row)
        rows.append(dict(rep=r, estimator=f"DDML-F ({tag})", beta1=res["bF"],
                         se=res["sF"],
                         cov_wald=float(abs(res["bF"] - BETA1) <= 1.96 * res["sF"]),
                         len_wald=3.92 * res["sF"]))

    for x in rows:
        x.update(drift=drift_kind, N=N, rho=rho, strength=st)
    return rows


def fit_first_stage_fast(Jtr, Xtr, hidden=25, epochs=120, lr=1e-2, c_lambda=1.1,
                         alpha=0.05, pilot_frac=0.3, val_frac=0.15, seed=0,
                         ups_cap=50.0, penalty="adaptive", patience=25):
    """Exact Eq. (6) adaptive-Ridge ReLU ERM matching Major_v2.fit_first_stage."""
    n, d = Jtr.shape
    if hidden <= 0:
        hidden = M.auto_width(n)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_pilot = max(20, int(pilot_frac * n))
    pilot, rest = idx[:n_pilot], idx[n_pilot:]
    n_val = max(10, int(val_frac * len(rest)))
    val, main = rest[:n_val], rest[n_val:]
    n_k = len(main)

    xm, xs = Xtr.mean(), Xtr.std() + 1e-12
    y = (Xtr - xm) / xs
    net = M.ShallowReLUNet(d, hidden, seed=seed)

    Jp, yp = Jtr[pilot], y[pilot]
    Jp2 = Jp * Jp
    Jm, ym = Jtr[main], y[main]
    Jm2 = Jm * Jm
    Jv, yv = Jtr[val], y[val]

    def _stats_and_step(J, J2, yt, ups, do_gamma=False, do_step=True):
        Z1 = J @ net.W1 + net.b1
        mask = Z1 > 0.0
        A1 = np.where(mask, Z1, 0.0)
        pred = (A1 @ net.W2 + net.b2).ravel()
        r = yt - pred
        db1 = mask * net.W2.ravel()[None, :]
        gamma = None
        if do_gamma:
            r2 = r * r
            gW1 = ((J2 * r2[:, None]).T @ (db1 * db1)).ravel() / len(yt)
            gb1 = (db1 * db1 * r2[:, None]).mean(0)
            gW2 = (A1 * A1 * r2[:, None]).mean(0)
            gb2 = np.array([r2.mean()])
            gamma = np.concatenate([gW1, gb1, gW2, gb2])
        if do_step:
            th = net.param_vector()
            dW1 = ((J * r[:, None]).T @ db1).ravel()
            db1_s = (db1 * r[:, None]).sum(0)
            dW2 = (A1 * r[:, None]).sum(0)
            db2_s = np.array([r.sum()])
            g_sum = np.concatenate([dW1, db1_s, dW2, db2_s])
            grad = -2.0 / len(yt) * g_sum + 2.0 * ups * th
            nrm = np.linalg.norm(grad)
            if nrm > 10.0:
                grad *= 10.0 / nrm
            net._t += 1
            net._m = 0.9 * net._m + 0.1 * grad
            net._v = 0.999 * net._v + 0.001 * grad * grad
            mh = net._m / (1.0 - 0.9 ** net._t)
            vh = net._v / (1.0 - 0.999 ** net._t)
            net.set_params(th - lr * mh / (np.sqrt(vh) + 1e-8))
        return gamma

    zero_ups = np.zeros(len(net.param_vector()))
    for _ in range(max(1, epochs // 2)):
        _stats_and_step(Jp, Jp2, yp, zero_ups, do_gamma=False, do_step=True)
    gamma_j = _stats_and_step(Jp, Jp2, yp, zero_ups, do_gamma=True, do_step=False)

    lam_n = c_lambda * np.sqrt(n_k) * np.sqrt(
        max(np.log(2 * hidden ** 2 / (np.pi * alpha ** 2)), 1e-6))
    best_val, best_th, ups = np.inf, net.param_vector(), np.zeros(1)
    stale = 0
    for ep in range(epochs):
        Z1 = Jm @ net.W1 + net.b1
        mask = Z1 > 0.0
        A1 = np.where(mask, Z1, 0.0)
        pred = (A1 @ net.W2 + net.b2).ravel()
        r = ym - pred
        db1 = mask * net.W2.ravel()[None, :]
        r2 = r * r
        Gamma_j = np.concatenate([
            ((Jm2 * r2[:, None]).T @ (db1 * db1)).ravel() / n_k,
            (db1 * db1 * r2[:, None]).mean(0),
            (A1 * A1 * r2[:, None]).mean(0),
            np.array([r2.mean()])
        ]) + 1e-6
        if penalty == "adaptive":
            ups = np.clip((lam_n / n_k) * (gamma_j / Gamma_j), 0.0, ups_cap)
        elif penalty == "uniform":
            ups = np.full_like(gamma_j, lam_n / n_k)
        else:
            ups = zero_ups
        th = net.param_vector()
        g_sum = np.concatenate([
            ((Jm * r[:, None]).T @ db1).ravel(),
            (db1 * r[:, None]).sum(0),
            (A1 * r[:, None]).sum(0),
            np.array([r.sum()])
        ])
        grad = -2.0 / n_k * g_sum + 2.0 * ups * th
        nrm = np.linalg.norm(grad)
        if nrm > 10.0:
            grad *= 10.0 / nrm
        net._t += 1
        net._m = 0.9 * net._m + 0.1 * grad
        net._v = 0.999 * net._v + 0.001 * grad * grad
        mh = net._m / (1.0 - 0.9 ** net._t)
        vh = net._v / (1.0 - 0.999 ** net._t)
        net.set_params(th - lr * mh / (np.sqrt(vh) + 1e-8))
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            pv = (np.maximum(Jv @ net.W1 + net.b1, 0.0) @ net.W2 + net.b2).ravel()
            vloss = np.mean((yv - pv) ** 2)
            if vloss < best_val:
                best_val, best_th = vloss, net.param_vector()
                stale = 0
            else:
                stale += 5
                if ep >= 35 and stale >= patience:
                    break
    net.set_params(best_th)

    tr_lin = np.concatenate([pilot, main])
    Jl_all = np.column_stack([np.ones(n), Jtr])
    lin_val = M.ridge_fit_predict(Jl_all[tr_lin], y[tr_lin], Jl_all[val], ridge=1e-4)
    lin_mse = float(np.mean((yv - lin_val) ** 2))
    use_net = best_val <= lin_mse
    coef_lin = None
    if not use_net:
        A = Jl_all.T @ Jl_all
        A += 1e-4 * np.trace(A) / A.shape[0] * np.eye(A.shape[0])
        coef_lin = np.linalg.solve(A, Jl_all.T @ y)

    th = net.param_vector()
    diag = dict(theta_norm=float(np.linalg.norm(th)),
                active_frac=float(np.mean(np.abs(th) > 1e-3)),
                ups_mean=float(ups.mean()), hidden=hidden,
                val_mse=float(best_val), lin_val_mse=lin_mse,
                used_net=float(use_net))

    def predict(Jte):
        if use_net:
            out = net.forward(Jte)[0]
        else:
            out = np.column_stack([np.ones(len(Jte)), Jte]) @ coef_lin
        return out * xs + xm
    return predict, diag


def worker_sc(args):
    r, scen, K_instr, N, rho, S, with_surr = args
    seed = r
    d = SE.simulate(N, 50, rho, K_instr, scen, seed, A_hump=1.0)
    unit = d["unit"]
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls), ("Fuller-raw", fit_fuller_raw)):
        b, s = fn(d, unit)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(abs(b - BETA1) <= 1.96 * s),
                         len_wald=3.92 * s))
    rows[-2]["F_X"] = SE.first_stage_F_2sls(d, unit)

    for tag, ms in (("simulated", 0.0), ("misspecified", 0.3)):
        rng_s = np.random.default_rng((10_000 if ms == 0 else 20_000) + seed)
        f_c, p_c, m_c = sim_moments_sc(d, S, rng_s, misspec=ms)
        res = ddml_eval(d, f_c, p_c, m_c, seed=seed)
        row = dict(rep=r, estimator=f"DDML-SIV ({tag})", beta1=res["b"],
                   se=res["se"],
                   cov_wald=float(abs(res["b"] - BETA1) <= 1.96 * res["se"]),
                   len_wald=3.92 * res["se"], F_X=res["FX"], F_R=res["FR"])
        row.update(res["ar"])
        rows.append(row)
        rows.append(dict(rep=r, estimator=f"DDML-F ({tag})", beta1=res["bF"],
                         se=res["sF"],
                         cov_wald=float(abs(res["bF"] - BETA1) <= 1.96 * res["sF"]),
                         len_wald=3.92 * res["sF"]))

    if with_surr:
        # Train ReLU surrogate (Eq. 6, Theorem 1) on N_emu=1000 synthetic media with S_emu=20 draws
        rng_e = np.random.default_rng(30_000 + seed)
        H_emu = rng_e.normal(0.0, 0.5, size=(1000, K_instr))
        z_emu = H_emu @ d["piw"]
        shape_emu = np.exp(z_emu) if scen == "many" else np.exp(-d["A"] * z_emu ** 2)
        eta_emu = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                               size=(1000, 20), random_state=rng_e).mean(1)
        f_emu = M.MU_MAX * shape_emu * eta_emu
        pred, diag = fit_first_stage_fast(H_emu, f_emu, hidden=25, epochs=250, seed=seed)
        f_hat = pred(d["H"]) * np.exp(M.GAMMA_W * d["W"][:, 4])
        # Use simulated p_cond (S=20) from the same emulator or S=200
        _, p_c, _ = sim_moments_sc(d, 200, np.random.default_rng(40_000 + seed))
        res_sur = ddml_eval(d, f_hat, p_c, f_hat * p_c, seed=seed)
        row_s = dict(rep=r, estimator="DDML-SIV (surrogate)", beta1=res_sur["b"],
                     se=res_sur["se"],
                     cov_wald=float(abs(res_sur["b"] - BETA1) <= 1.96 * res_sur["se"]),
                     len_wald=3.92 * res_sur["se"], F_X=res_sur["FX"],
                     F_R=res_sur["FR"], used_net=diag["used_net"])
        row_s.update(res_sur["ar"])
        rows.append(row_s)

    for x in rows:
        x.update(scenario=scen, K_instr=K_instr, N=N, rho=rho)
    return rows


def summ_df(df, group_cols):
    out = []
    for keys, g in df.groupby(group_cols + ["estimator"], sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        err = g["beta1"] - BETA1
        row = dict(zip(group_cols + ["estimator"], keys))
        row.update(
            reps=len(g),
            bias=float(np.median(err)),
            mad=float(np.median(np.abs(err))),
            rmse=float(np.sqrt(np.mean(err ** 2))),
            cov_wald=float(g["cov_wald"].mean()),
            len_wald=float(np.median(g["len_wald"])),
            F_X=float(np.median(g["F_X"].dropna())) if g["F_X"].notna().any() else np.nan,
        )
        for k in ("proj", "sub"):
            ck, uk, lk = f"cov_ar_{k}", f"unb_ar_{k}", f"len_ar_{k}"
            if ck in g and g[ck].notna().any():
                row[ck] = float(g[ck].mean())
                row[uk] = float(g[uk].mean())
                row[lk] = float(np.median(g[lk].dropna()))
        if "used_net" in g and g["used_net"].notna().any():
            row["used_net"] = float(g["used_net"].mean())
        out.append(row)
    return pd.DataFrame(out)


def main():
    mode = sys.argv[1]
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    t_all = time.time()

    if mode == "plasmode":
        out_dir = "results/plasmode_upgraded"
        os.makedirs(out_dir, exist_ok=True)
        drift_50 = pd.read_csv("data/plate/drift_empirical_plate_16-23oct.csv",
                               index_col=0).values
        cells = [
            ("empirical", 15, 0.9, "strong"), ("empirical", 30, 0.9, "strong"),
            ("empirical", 60, 0.9, "strong"),
            ("ar1", 15, 0.9, "strong"), ("ar1", 30, 0.9, "strong"),
            ("ar1", 60, 0.9, "strong"),
            ("empirical", 15, 0.0, "strong"),
            ("empirical", 15, 0.9, "weak"), ("empirical", 60, 0.9, "weak"),
        ]
        all_rows = []
        with Pool(jobs) as pool:
            for dk, N, rho, st in cells:
                t0 = time.time()
                todo = [(r, N, dk, drift_50 if dk == "empirical" else None, rho, st, 200)
                        for r in range(reps)]
                res = pool.map(worker_pm, todo, chunksize=8)
                flat = [x for sub in res for x in sub]
                all_rows.extend(flat)
                print(f"[plasmode] {dk} N={N} rho={rho} {st}: {time.time()-t0:.1f}s", flush=True)
        df = pd.DataFrame(all_rows)
        df.to_csv(f"{out_dir}/all_plasmode.csv", index=False)
        s = summ_df(df, ["drift", "rho", "strength", "N"])
        s.to_csv(f"{out_dir}/summary.csv", index=False)
        print(s.round(3).to_string(index=False))

    elif mode in ("table1", "table1_lin"):
        out_dir = "results/table1_upgraded"
        os.makedirs(out_dir, exist_ok=True)
        fs_list = ("linear",) if mode == "table1_lin" else ("linear", "nonlinear")
        cells = []
        for fs in fs_list:
            C10, C4 = (0.73, 0.55) if fs == "linear" else (1.23, 0.92)
            for st, C in (("strong", np.nan), ("weak", C10), ("weak", C4), ("weak", 0.1414)):
                for N in (20, 40, 80):
                    cells.append((fs, st, C, N))
        frames = []
        with Pool(jobs) as pool:
            for fs, st, C, N in cells:
                tag = "strong" if st == "strong" else f"C{C}"
                cpath = f"{out_dir}/{fs}_{tag}_N{N}.csv"
                if os.path.exists(cpath):
                    frames.append(pd.read_csv(cpath))
                    continue
                t0 = time.time()
                todo = [(r, N, fs, st, C, 0.9, 200) for r in range(reps)]
                res = pool.map(worker_t1, todo, chunksize=8)
                flat = [x for sub in res for x in sub]
                dfc = pd.DataFrame(flat)
                dfc.to_csv(cpath, index=False)
                frames.append(dfc)
                msg = f"[table1] {fs} {tag} N={N}: {time.time()-t0:.1f}s\n"
                with open(f"{out_dir}/progress.log", "a") as lf:
                    lf.write(msg)
                print(msg.strip(), flush=True)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(f"{out_dir}/all_table1.csv", index=False)
        s = summ_df(df, ["first_stage", "strength", "C", "N"])
        s.to_csv(f"{out_dir}/summary.csv", index=False)
        print(s.round(3).to_string(index=False))

    elif mode == "scenarios":
        out_dir = "results/scenarios_upgraded"
        os.makedirs(out_dir, exist_ok=True)
        cells = [
            ("humped", 12, 40, True),
            ("humped", 12, 80, True),
            ("many", 12, 40, True),
            ("many", 24, 40, True),
            ("many", 48, 40, True),
            ("many", 48, 20, False),
        ]
        frames = []
        with Pool(jobs) as pool:
            for scen, K, N, ws in cells:
                cpath = f"{out_dir}/{scen}_K{K}_N{N}.csv"
                if os.path.exists(cpath):
                    frames.append(pd.read_csv(cpath))
                    continue
                t0 = time.time()
                todo = [(r, scen, K, N, 0.9, 200, ws) for r in range(reps)]
                res = pool.map(worker_sc, todo, chunksize=8)
                flat = [x for sub in res for x in sub]
                dfc = pd.DataFrame(flat)
                dfc.to_csv(cpath, index=False)
                frames.append(dfc)
                msg = f"[scenarios] {scen} K={K} N={N} surr={ws}: {time.time()-t0:.1f}s\n"
                with open(f"{out_dir}/progress.log", "a") as lf:
                    lf.write(msg)
                print(msg.strip(), flush=True)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(f"{out_dir}/all_scenarios.csv", index=False)
        s = summ_df(df, ["scenario", "K_instr", "N"])
        s.to_csv(f"{out_dir}/summary.csv", index=False)
        print(s.round(3).to_string(index=False))

    print(f"Total elapsed: {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
