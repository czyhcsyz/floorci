"""Per-task estimates, centres and scales.

For task j everything that shapes its interval comes from the other tasks (the weight of the judge's scores, the
centre, the error scale tau~_j and the reference scale s~_j); task j's own labels enter only its estimate
theta_hat_j and standard error s_hat_j.
"""

import numpy as np
from scipy.stats import norm


def suff(groups, draws):
    """Labelled-sample statistics per task ((co)variances with ddof 1).
    groups: [(y, h)] per task over all its items; draws: indices of the labelled items per task."""
    K = len(groups)
    out = {k: np.empty(K) for k in ['n', 'N', 'ybar', 'hbar', 'hpool', 'Syy', 'Shh', 'Syh', 'C', 'V']}
    out['allsame'] = np.zeros(K, bool)
    for i, ((y, h), d) in enumerate(zip(groups, draws)):
        yl, hl = y[d], h[d]
        n = len(d)
        dy, dh = yl - yl.mean(), hl - hl.mean()
        out['n'][i] = n
        out['N'][i] = len(y)
        out['ybar'][i] = yl.mean()
        out['hbar'][i] = hl.mean()
        out['hpool'][i] = h.mean()
        out['C'][i] = dy @ dh
        out['V'][i] = dh @ dh
        out['Syy'][i] = dy @ dy / (n - 1)
        out['Shh'][i] = dh @ dh / (n - 1)
        out['Syh'][i] = dy @ dh / (n - 1)
        out['allsame'][i] = bool(np.all(yl == yl[0]))
    return out


def centre_design(S):
    """Design of the centre: intercept and the judge's mean score in each task; no ridge, no offset."""
    K = len(S['n'])
    one = np.ones((K, 1))
    hp = S['hpool'][:, None]
    return np.hstack([one, hp]), np.zeros(2), np.zeros(K)


def loo_l2o(X, ridge):
    """Least-squares hat-matrix pieces: W (leave-one-out weights, zero diagonal) and a map from y to the
    leave-two-out residuals."""
    A = np.linalg.inv(X.T @ X + np.diag(ridge))
    H = X @ A @ X.T
    hjj = np.diag(H).copy()
    W = H / (1 - hjj)[:, None]
    np.fill_diagonal(W, 0.0)

    def R(y):
        e = y - H @ y
        ek = e[None, :] + H * (e / (1 - hjj))[:, None]
        hk = hjj[None, :] + H**2 / (1 - hjj)[:, None]
        out = ek / (1 - hk)
        np.fill_diagonal(out, np.nan)
        return out

    return W, R


def median_excl_rows(M):
    """med[j, k] = median of row j of M with element k removed."""
    K = M.shape[1]
    o = np.argsort(M, axis=1, kind='stable')
    s = np.take_along_axis(M, o, 1)
    rank = np.empty_like(o)
    np.put_along_axis(rank, o, np.arange(K)[None, :].repeat(M.shape[0], 0), 1)
    m = K - 1

    def kth(i):
        return np.where(i < rank, s[:, [i]], s[:, [min(i + 1, K - 1)]])

    if m % 2 == 1:
        return kth(m // 2)
    return 0.5 * (kth(m // 2 - 1) + kth(m // 2))


def median_excl2_rows(M):
    """med[j, k] = median of row j of M with elements j and k removed (k != j); med[j, j] = row j without j.
    Used for the fallback standard error of task k inside task j's construction, so that nothing chosen for
    task j depends on its own labels."""
    Kr, K = M.shape
    o = np.argsort(M, axis=1, kind='stable')
    s = np.take_along_axis(M, o, 1)
    rank = np.empty_like(o)
    np.put_along_axis(rank, o, np.arange(K)[None, :].repeat(Kr, 0), 1)
    rj = rank[np.arange(Kr), np.arange(Kr)][:, None]  # rank of task j's own element in its row
    r1, r2 = np.minimum(rj, rank), np.maximum(rj, rank)

    def kth(i):  # i-th smallest of the K - 2 remaining values
        p = np.full(rank.shape, i)
        for _ in range(3):
            p = i + (r1 <= p) + (r2 <= p)
        return np.take_along_axis(s, np.minimum(p, K - 1), 1)

    m = K - 2
    out = kth(m // 2) if m % 2 == 1 else 0.5 * (kth(m // 2 - 1) + kth(m // 2))
    d = median_excl_rows(M)
    out[np.arange(Kr), np.arange(Kr)] = d[np.arange(Kr), np.arange(Kr)]
    return out


def truncated_mean(t2, V):
    """Positive version of a moment estimate t2 with variance V: the mean of a normal(t2, V) truncated at zero."""
    sd = np.sqrt(V)
    return t2 + sd * np.exp(norm.logpdf(t2 / sd) - norm.logcdf(t2 / sd))


def prep(S, delta):
    """Per-task inputs: lam (weight of the judge's scores), theta_hat, se_hat, centre, tau (error scale of the
    centre), s_ref (reference scale), fallback flags and nu = n - 1.  delta: label resolution, used for the
    fallback standard error."""
    X, ridge, off = centre_design(S)
    K = len(S['n'])
    n, N = S['n'], S['N']
    fpc = 1 - n / N
    cfac = np.sqrt(fpc / n)
    lam = np.clip((S['C'].sum() - S['C']) / (S['V'].sum() - S['V']), 0.0, 1.0)
    dh = S['hpool'] - S['hbar']
    W, Rmap = loo_l2o(X, ridge)
    R1, R2 = Rmap(S['ybar'] - off), Rmap(dh)
    L = lam[:, None]
    S2 = np.maximum(S['Syy'][None, :] - 2 * L * S['Syh'][None, :] + L**2 * S['Shh'][None, :], 0.0)  # [j, k]
    med = median_excl_rows(np.sqrt(S2))  # [j, k]: row j without k (s~_j = cfac_j med[j, j])
    med2 = median_excl2_rows(np.sqrt(S2))  # [j, k]: row j without j and k (fallback of k != j)
    se2 = fpc[None, :] * S2 / n[None, :]
    trig = S['allsame'][None, :] | (S2 <= 0)
    fb_val = np.maximum(np.maximum(se2, ((delta / n) ** 2 * fpc)[None, :]), (cfac[None, :] * med2) ** 2)
    se2 = np.where(trig, fb_val, se2)
    z = (R1 + L * R2) ** 2 - se2
    np.fill_diagonal(z, np.nan)
    t2 = np.nanmean(z, 1)
    V = np.nanvar(z, axis=1, ddof=1) / (K - 1)
    jj = np.arange(K)
    return {
        'lam': lam,
        'theta_hat': S['ybar'] + lam * dh,
        'se_hat': np.sqrt(se2[jj, jj]),
        'centre': off + W @ (S['ybar'] - off) + lam * (W @ dh),
        'tau': np.sqrt(truncated_mean(t2, V)),
        's_ref': cfac * med[jj, jj],
        'fallback': trig[jj, jj],
        'nu': (n - 1).astype(int),
    }
