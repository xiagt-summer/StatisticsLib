import numpy as np
from scipy import stats

def _newey_west_se_mean(x, lag=None, prewhiten=True):
    """NW-HAC SE of the sample mean (optionally AR(1) prewhiten)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2: return np.nan
    x_c = x - x.mean()

    # AR(1) prewhitening
    scale = 1.0
    y = x_c
    if prewhiten and n >= 3:
        y1, y0 = x_c[1:], x_c[:-1]
        denom = np.dot(y0, y0)
        phi = np.dot(y0, y1) / denom if denom > 1e-12 else 0.0
        eps = y1 - phi * y0
        y = eps
        scale = 1.0 / max((1.0 - phi) ** 2, 1e-12)

    n_eff = y.size
    if n_eff < 2: return np.nan

    # automatic bandwidth (Andrews–Monahan style)
    if lag is None:
        lag = int(np.floor(4 * (n_eff / 100.0) ** (2.0 / 9.0)))
        lag = max(lag, 1)

    # Bartlett kernel long-run variance
    gamma0 = np.dot(y, y) / n_eff
    lrv = gamma0
    max_k = min(lag, n_eff - 1)
    for k in range(1, max_k + 1):
        cov_k = np.dot(y[k:], y[:-k]) / n_eff
        w = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * w * cov_k

    se = np.sqrt(lrv * scale / n_eff)
    return se


def _stationary_bootstrap(x, B=5000, avg_block=None, rng=None):
    """Stationary bootstrap indices (Politis & Romano, 1994)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if rng is None:
        rng = np.random.default_rng()
    if avg_block is None:
        avg_block = max(5, int(round(1.5 * n ** (1/3))))
    p = 1.0 / float(avg_block)

    out = np.empty((B, n), dtype=int)
    for b in range(B):
        t = 0
        start = rng.integers(0, n)
        while t < n:
            L = 1
            while (t + L < n) and (rng.random() > p):
                L += 1
            end = min(n, t + L)
            take = end - t
            src = (start + np.arange(take)) % n
            out[b, t:end] = src
            t = end
            start = rng.integers(0, n)
    return out


def t_test_pvalue(data, x0=0.0, method='hac',
                  hac_lag=None, hac_prewhiten=True, use_normal=True,
                  B=20000, avg_block=None, random_state=None,
                  studentized=True):
    """
    Two-sided p-value for H0: E[X] = x0.
      method: 'classic' | 'hac' | 'bootstrap'
      bootstrap: stationary bootstrap under H0 with plus-one p-value.
                 If studentized=True, uses bootstrap-t with NW-HAC SE.
    """
    x = np.asarray(data, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 2:
        return np.nan

    m = x.mean()
    diff = m - x0

    if method == 'classic':
        se = np.std(x, ddof=1) / np.sqrt(n)
        if se <= 0:
            return 1.0 if abs(diff) < 1e-15 else 0.0
        t_stat = diff / se
        return float(2 * stats.t.sf(abs(t_stat), df=n-1))

    elif method == 'hac':
        se = _newey_west_se_mean(x, lag=hac_lag, prewhiten=hac_prewhiten)
        if not np.isfinite(se) or se <= 0:
            return np.nan
        t_stat = diff / se
        if use_normal or n > 50:
            return float(2 * stats.norm.sf(abs(t_stat)))
        else:
            # HAC with t df isn't exact; normal is typical, but keep option
            return float(2 * stats.t.sf(abs(t_stat), df=n-1))

    elif method == 'bootstrap':
        rng = np.random.default_rng(random_state)

        # enforce H0 by centering to mean x0
        x_null = x - m + x0

        # observed statistic
        if studentized:
            se_obs = _newey_west_se_mean(x, lag=hac_lag, prewhiten=hac_prewhiten)
            if not np.isfinite(se_obs) or se_obs <= 0:
                return np.nan
            t_obs = diff / se_obs
        else:
            t_obs = diff  # compare absolute mean difference

        # resample indices (overlapping stationary blocks)
        idx = _stationary_bootstrap(x_null, B=B, avg_block=avg_block, rng=rng)

        # bootstrap statistics under H0
        if studentized:
            t_star = np.empty(B, dtype=float)
            for b in range(B):
                xb = x_null[idx[b]]  # mean is ~ x0
                mb = xb.mean() - x0
                seb = _newey_west_se_mean(xb, lag=hac_lag, prewhiten=hac_prewhiten)
                if not np.isfinite(seb) or seb <= 0:
                    t_star[b] = 0.0  # conservative fallback
                else:
                    t_star[b] = mb / seb
            # plus-one rule, two-sided via absolute value
            p = (1 + np.sum(np.abs(t_star) >= np.abs(t_obs))) / (B + 1.0)
            return float(p)
        else:
            # non-studentized: compare |mean - x0|
            m_star = np.abs(x_null[idx].mean(axis=1) - x0)
            p = (1 + np.sum(m_star >= np.abs(diff))) / (B + 1.0)
            return float(p)

    else:
        raise ValueError("method must be 'classic', 'hac', or 'bootstrap'")
