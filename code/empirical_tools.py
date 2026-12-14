"""Shared tools for the empirical analyses and the sign-restricted IV simulations.

All instrumental-variable estimators here are for one endogenous regressor and one
(constructed) instrument, after partialling out exogenous controls, with
cluster-robust inference at the culture (well or pair) level.
"""
import numpy as np
from scipy import stats
from scipy.special import erfcx


def resid(v, A):
    """Residual of v after least squares on the columns of A."""
    return v - A @ np.linalg.lstsq(A, v, rcond=None)[0]


def cl_iv(y, x, z, g):
    """Just-identified IV theta = z'y / z'x with cluster-robust SE (clusters g)."""
    th = (z @ y) / (z @ x)
    sc = np.bincount(g, weights=z * (y - th * x))
    G = len(sc)
    se = np.sqrt((sc @ sc) * G / (G - 1)) / abs(z @ x)
    return th, se


def cl_first_stage_F(x, z, g):
    pi = (z @ x) / (z @ z)
    sc = np.bincount(g, weights=z * (x - pi * z))
    G = len(sc)
    V = (sc @ sc) * G / (G - 1) / (z @ z) ** 2
    return pi ** 2 / V


def rf_fs_cov(y, x, z, g):
    """Reduced-form and first-stage coefficients on z and their joint
    cluster-robust covariance (both regressions on the same partialled z)."""
    zz = z @ z
    xi1, xi2 = (z @ y) / zz, (z @ x) / zz
    s1 = np.bincount(g, weights=z * (y - xi1 * z)) / zz
    s2 = np.bincount(g, weights=z * (x - xi2 * z)) / zz
    G = len(s1)
    S = np.cov(np.vstack([s1, s2]), bias=True) * G * G / (G - 1)
    return xi1, xi2, S


def mills(x):
    """(1 - Phi(x)) / phi(x), numerically stable for all x."""
    return np.sqrt(np.pi / 2.0) * erfcx(x / np.sqrt(2.0))


def unbiased_iv(xi1, xi2, S, sign=1.0):
    """Andrews & Armstrong (2017, Quant. Econ. 8:479-503) unbiased estimator for
    one instrument and a first stage of known sign.

    xi1, xi2: reduced-form and first-stage coefficients; S: their 2x2 covariance.
    sign: known sign of the first-stage coefficient (+1 or -1).
    tau_hat is unbiased for 1/pi when xi2 ~ N(pi, s2^2) and pi has the given sign;
    beta_U = s12/s2^2 + tau_hat * (xi1 - s12/s2^2 * xi2).
    """
    xi1, xi2 = sign * xi1, sign * xi2
    s2 = np.sqrt(S[1, 1])
    s12 = sign * sign * S[0, 1]
    tau = mills(xi2 / s2) / s2
    d = s12 / S[1, 1]
    return d + tau * (xi1 - d * xi2)


def ar_set(y, x, z, g, crit):
    """Exact Anderson-Rubin set {b: N sbar(b)^2 <= crit * S(b)}, s_i(b) = a_i - b d_i.
    Returns (kind, value) with kind in bounded / union / all / empty / ray_le / ray_ge."""
    a = np.bincount(g, weights=z * y)
    dd = np.bincount(g, weights=z * x)
    n = len(a)
    va, vd = a.var(ddof=1), dd.var(ddof=1)
    cad = np.cov(a, dd, ddof=1)[0, 1]
    A = n * dd.mean() ** 2 - crit * vd
    B = -2 * n * a.mean() * dd.mean() + 2 * crit * cad
    C = n * a.mean() ** 2 - crit * va
    disc = B * B - 4 * A * C
    if abs(A) < 1e-300:
        if abs(B) < 1e-300:
            return ('all' if C <= 0 else 'empty', None)
        r0 = -C / B
        return ('ray_le', r0) if B > 0 else ('ray_ge', r0)
    if disc < 0:
        return ('empty', None) if A > 0 else ('all', None)
    r1, r2 = sorted([(-B - np.sqrt(disc)) / (2 * A), (-B + np.sqrt(disc)) / (2 * A)])
    return ('bounded', (r1, r2)) if A > 0 else ('union', (r1, r2))


def fmt_ar(kind, v, nd=2):
    f = '%%.%df' % nd
    if kind == 'bounded':
        return ('[' + f + ',\\ ' + f + ']') % v
    if kind == 'union':
        return ('(-\\infty,\\ ' + f + ']\\cup[' + f + ',\\ \\infty)') % v
    if kind == 'all':
        return '(-\\infty,\\ \\infty)'
    if kind == 'empty':
        return '\\emptyset'
    if kind == 'ray_le':
        return ('(-\\infty,\\ ' + f + ']') % v
    return ('[' + f + ',\\ \\infty)') % v
