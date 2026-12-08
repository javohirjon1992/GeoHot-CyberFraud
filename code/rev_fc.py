"""Forecast revision: rolling origin, weekly re-estimation for every model, horizons 1/2/4,
negative binomial log score and 90% prediction-interval coverage, paired differences."""
import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scipy.stats import nbinom, poisson
from scenario import *
from geo import *
from run_all import prepare
from cmp5 import em_gen
REPS = int(ARGV[0]) if ARGV else 30
WIN, H = 26, (1, 2, 4)

def fit(Ytr, Wx, betas):
    best = None
    for b in betas:
        g = geo_kernel(b, LAGS) if b is not None else np.array([1.0])
        mu, a_s, a_n, ll = em_gen(Ytr, Wx, g, iters=300)
        if best is None or ll > best[0]: best = (ll, g, mu, a_s, a_n)
    return best[1:]

def path(Yhist, Wx, g, mu, a_s, a_n, hmax):
    """Mean forecasts for weeks t..t+hmax-1, plugging predicted means into the history."""
    Y = list(Yhist[-len(g):]); out = []
    for _ in range(hmax):
        S = sum(g[l] * Y[-1 - l] for l in range(len(g)))
        m = mu + a_s * S + (a_n * (Wx @ S) if Wx is not None else 0); out.append(m); Y.append(m)
    return np.array(out)

def insample_phi(Ytr, Wx, g, mu, a_s, a_n):
    S = lagged(Ytr, g); m = mu[None] + a_s * S + (a_n * (S @ Wx.T) if Wx is not None else 0)
    m = np.maximum(m[len(g):], 1e-6); y = Ytr[len(g):]
    return max(float(((y - m) ** 2 / m).mean()), 1.0)

def score(m, phi, y):
    m = np.maximum(m, 1e-6)
    if phi <= 1.0001:
        lp = poisson.logpmf(y, m); lo, hi = poisson.ppf(0.05, m), poisson.ppf(0.95, m)
    else:
        r = m / (phi - 1); p = r / (r + m)
        lp = nbinom.logpmf(y, r, p); lo, hi = nbinom.ppf(0.05, r, p), nbinom.ppf(0.95, r, p)
    return -lp, (y >= lo) & (y <= hi)

R = {}
for rep in range(REPS):
    rng = np.random.default_rng(9000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    P = sc['P']; Wp = P[:, None] * sc['Wr'] / P[None, :]; Yw = np.maximum(d['Zw'], 0); yt = sc['Yt'].astype(float)
    ez = sc['zones'][EMERGE_Z]
    acc = {}
    for t in range(40, 52):
        Ytr = Yw[t - WIN - LAGS:t]
        fc = {}
        for nm, Wx, betas in [('network_hawkes', Wp, [0.3, 0.5, 0.7]), ('hawkes_unadj', sc['Wr'], [0.3, 0.5, 0.7]),
                              ('hawkes_univariate', None, [0.3, 0.5, 0.7]), ('hhh4', sc['Wr'], [None])]:
            g, mu, a_s, a_n = fit(Ytr, Wx, betas)
            fc[nm] = (path(Yw[:t], Wx, g, mu, a_s, a_n, max(H)), insample_phi(Ytr, Wx, g, mu, a_s, a_n))
        # SES with alpha chosen on the window
        best = None
        for a in (0.1, 0.2, 0.3, 0.5):
            L = Ytr[0].copy(); e = []
            for k in range(1, len(Ytr)):
                e.append(((Ytr[k] - L) ** 2 / np.maximum(L, 1e-3)).mean()); L = a * Ytr[k] + (1 - a) * L
            mae = np.mean(e[8:])
            L2 = Yw[0].copy()
            for k in range(1, t): L2 = a * Yw[k - 1] + (1 - a) * L2
            L2 = a * Yw[t - 1] + (1 - a) * L2
            if best is None or mae < best[0]: best = (mae, L2, max(float(np.mean(e[8:])), 1.0))
        fc['ses'] = (np.tile(best[1], (max(H), 1)), best[2])
        nv = Yw[t - 1]; fc['naive'] = (np.tile(nv, (max(H), 1)), max(float(((Ytr[1:] - Ytr[:-1]) ** 2 / np.maximum(Ytr[:-1], 1)).mean()) / 2, 1.0))
        for nm, (mp, phi) in fc.items():
            for h in H:
                y = yt[t + h - 1]; m = mp[h - 1]
                yo = np.round(Yw[t + h - 1]).astype(int)  # observed (enriched) counts: the only target available in practice
                ls, cov = score(m, phi, yo)
                a_ = acc.setdefault((nm, h), [[], [], [], [], []])
                a_[0].append(np.abs(m - y).mean()); a_[1].append(((m - y) ** 2).mean()); a_[2].append(np.abs(m - y)[ez].mean())
                a_[3].append(ls.mean()); a_[4].append(cov.mean())
    for (nm, h), a_ in acc.items():
        R.setdefault(f'{nm}|{h}', []).append([np.mean(a_[0]), np.sqrt(np.mean(a_[1])), np.mean(a_[2]), np.mean(a_[3]), np.mean(a_[4])])
    print(rep, {k: np.round(np.mean(v, 0), 3).tolist() for k, v in R.items() if k.endswith('|1')}, flush=True)
out = {}
for k, v in R.items():
    a = np.array(v); out[k] = {'mean': a.mean(0).round(4).tolist(), 'ci': (1.96 * a.std(0, ddof=1) / np.sqrt(len(a))).round(4).tolist()}
# paired differences vs network_hawkes
for h in H:
    base = np.array(R[f'network_hawkes|{h}'])
    for nm in ['ses', 'hhh4', 'naive', 'hawkes_unadj', 'hawkes_univariate']:
        dlt = np.array(R[f'{nm}|{h}']) - base
        out[f'diff_{nm}_minus_nh|{h}'] = {'mean': dlt.mean(0).round(4).tolist(), 'ci': (1.96 * dlt.std(0, ddof=1) / np.sqrt(len(dlt))).round(4).tolist()}
json.dump(out, open('rev_out/fc.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in out.items() if k.endswith('|1')}, indent=1))
