"""V4 qiyosi: hhh4 (endemik-epidemik, Held va b. 2005), bir o'lchovli Hawkes, aholiga moslashtirilmagan tarmoq Hawkes,
eksponensial silliqlash; ARIMA o'rniga mahalliy darajali eksponensial silliqlash."""
import numpy as np, json
from scipy.special import xlogy
from scenario import *
from geo import *
from run_all import prepare

def em_gen(Yt, Wx, g, iters=400, tol=1e-8):
    T, n = Yt.shape; S = lagged(Yt, g); N = S @ Wx.T if Wx is not None else np.zeros_like(S)
    mu = Yt.mean(0) * 0.5 + 1e-3; a_s, a_n = 0.2, (0.2 if Wx is not None else 0.0); ll = []
    for it in range(iters):
        lam = mu[None, :] + a_s * S + a_n * N
        ll.append((xlogy(Yt, lam) - lam).sum())
        mu = (mu[None, :] / lam * Yt).sum(0) / T + 1e-9
        a_s_new = (a_s * S / lam * Yt).sum() / S.sum()
        a_n = (a_n * N / lam * Yt).sum() / N.sum() if Wx is not None else 0.0
        a_s = a_s_new
        if it > 2 and abs(ll[-1] - ll[-2]) < tol * abs(ll[-1]): break
    return mu, a_s, a_n, ll[-1]

def fit_pred(Yw, Wx, betas):
    best = None
    for b in betas:
        g = geo_kernel(b, LAGS) if b is not None else np.array([1.0])
        mu, a_s, a_n, ll = em_gen(Yw[:40], Wx, g)
        if best is None or ll > best[0]: best = (ll, g, mu, a_s, a_n)
    _, g, mu, a_s, a_n = best
    S = lagged(Yw, g); N = S @ Wx.T if Wx is not None else 0
    return mu[None, :] + a_s * S + a_n * N, (a_s, a_n)

def ses(Yw, alphas=(0.1, 0.2, 0.3, 0.5)):
    best = None
    for a in alphas:
        L = Yw[0].copy(); pr = [L.copy()]
        for t in range(1, len(Yw)):
            L = a * Yw[t - 1] + (1 - a) * L; pr.append(L.copy())
        pr = np.array(pr); e = np.abs(pr[8:40] - Yw[8:40]).mean()
        if best is None or e < best[0]: best = (e, pr)
    return best[1]

def main():
    FC = {}
    for rep in range(30):
        rng = np.random.default_rng(9000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
        P = sc['P']; Wp = P[:, None] * sc['Wr'] / P[None, :]; Yw = np.maximum(d['Zw'], 0); ytrue = sc['Yt'].astype(float)
        preds = {}
        preds['network_hawkes'], _ = fit_pred(Yw, Wp, [0.3, 0.5, 0.7])
        preds['hawkes_rownorm'], _ = fit_pred(Yw, sc['Wr'], [0.3, 0.5, 0.7])
        preds['hawkes_univariate'], _ = fit_pred(Yw, None, [0.3, 0.5, 0.7])
        preds['hhh4'], _ = fit_pred(Yw, sc['Wr'], [None])
        preds['ses'] = ses(Yw)
        preds['naive'] = np.vstack([Yw[:1], Yw[:-1]])
        ez = sc['zones'][EMERGE_Z]
        for k, pr in preds.items():
            e = pr[40:52] - ytrue[40:52]
            FC.setdefault(k, []).append([np.abs(e).mean(), np.sqrt((e ** 2).mean()), np.abs(e[:, ez]).mean()])
        print(rep, flush=True)
    out = {k: np.mean(v, 0).round(4).tolist() for k, v in FC.items()}
    json.dump(out, open('cmp5.json', 'w'), indent=1); print(json.dumps(out, indent=1))
    
if __name__ == "__main__":
    main()
