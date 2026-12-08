"""V2 qiyosi: erkin shakldagi skan (FlexScan), ULS skan, G_i* + FDR; quvvat va FWER."""
import numpy as np, json, time, itertools
from scipy import sparse
from scipy.stats import norm
from bh import multipletests
from sklearn.metrics import roc_auc_score
from scenario import *
from geo import *
from run_all import prepare, F, GH

def flex_zones(W, pts, K=8):
    n = len(pts); D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    zones = set()
    for c in range(n):
        nn = np.argsort(D[c])[1:K]
        for m in range(1 << (K - 1)):
            Z = [c] + [nn[j] for j in range(K - 1) if m >> j & 1]
            # bog'lanishni tekshirish
            seen = {c}; st = [c]; Zs = set(Z)
            while st:
                u = st.pop()
                for v in np.flatnonzero(W[u]):
                    if v in Zs and v not in seen: seen.add(v); st.append(v)
            if len(seen) == len(Z): zones.add(tuple(sorted(Z)))
    zones = list(zones)
    rows = np.repeat(np.arange(len(zones)), [len(z) for z in zones]); cols = np.concatenate(zones)
    return zones, sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(zones), n))

def zone_scan(y, E, zones, Zm, rng, R=99, pmax=0.2, alpha=0.05):
    E = E * y.sum() / E.sum(); Y = y.sum(); ez = Zm @ E; ok = ez <= pmax * E.sum()
    def stat(yy):
        L = llr(Zm @ yy, ez, yy.sum()); L[~ok] = 0; return L
    L = stat(y)
    mx = np.array([stat(rng.multinomial(int(round(Y)), E / E.sum()).astype(float)).max() for _ in range(R)])
    hot = np.zeros(len(y), bool)
    for k in np.argsort(-L):
        if L[k] <= 0: break
        p = (1 + (mx >= L[k]).sum()) / (R + 1)
        if p > alpha: break
        Z = list(zones[k])
        if hot[Z].any(): continue
        hot[Z] = True
    sc_ = np.zeros(len(y))
    for k in np.argsort(-L)[:500]:
        for i in zones[k]: sc_[i] = max(sc_[i], L[k])
    return hot, sc_

def uls(y, E, W, rng, R=99, pmax=0.2, alpha=0.05):
    from scipy.sparse.csgraph import connected_components
    E = E * y.sum() / E.sum()
    def cands(yy):
        r = yy / E; out = set()
        for t in np.unique(r)[::-1][:80]:
            m = r >= t; idx = np.flatnonzero(m)
            k, lab = connected_components(sparse.csr_matrix(W[np.ix_(idx, idx)]), directed=False)
            for c in range(k): out.add(tuple(idx[lab == c]))
        return list(out)
    def stat(yy):
        zs = cands(yy); L = np.array([llr(yy[list(z)].sum(), E[list(z)].sum(), yy.sum()) if E[list(z)].sum() <= pmax * E.sum() else 0 for z in zs])
        return zs, L
    zs, L = stat(y)
    Y = int(round(y.sum()))
    mx = np.array([stat(rng.multinomial(Y, E / E.sum()).astype(float))[1].max() for _ in range(R)])
    hot = np.zeros(len(y), bool)
    for k in np.argsort(-L):
        if L[k] <= 0: break
        if (1 + (mx >= L[k]).sum()) / (R + 1) > alpha: break
        Z = list(zs[k])
        if hot[Z].any(): continue
        hot[Z] = True
    sc_ = np.zeros(len(y))
    for k in np.argsort(-L)[:300]:
        for i in zs[k]: sc_[i] = max(sc_[i], L[k])
    return hot, sc_

def gi_fdr(r, W):
    z = gi_star(r, W); p = norm.sf(z)
    return multipletests(p, 0.05, 'fdr_bh')[0], z

P_, N_, T_ = {}, {}, {}
for rep in range(30):
    rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum(); tr = sc['truth']; W = sc['W']
    zones, Zm = flex_zones(W, sc['pts'])
    for nm, f in [('flex', lambda: zone_scan(yh, En, zones, Zm, rng)), ('uls', lambda: uls(yh, En, W, rng)),
                  ('gi_fdr', lambda: gi_fdr(yh / En, W))]:
        t = time.time(); h, s = f(); T_.setdefault(nm, []).append(time.time() - t)
        P_.setdefault(nm, []).append(F(h, tr) + [roc_auc_score(tr, s)])
    # nol ssenariy
    rng = np.random.default_rng(5000 + rep); sc0 = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=0.0); d0 = prepare(sc0, rng)
    y0, E0 = d0['yh'], d0['E']; En0 = E0 * y0.sum() / E0.sum()
    z0, Zm0 = flex_zones(sc0['W'], sc0['pts'])
    N_.setdefault('flex', []).append(bool(zone_scan(y0, En0, z0, Zm0, rng)[0].any()))
    N_.setdefault('uls', []).append(bool(uls(y0, En0, sc0['W'], rng)[0].any()))
    N_.setdefault('gi_fdr', []).append(bool(gi_fdr(y0 / En0, sc0['W'])[0].any()))
    print(rep, {k: np.round(np.mean(v, 0), 3).tolist() for k, v in P_.items()}, flush=True)
out = {'prf_auc': {k: np.mean(v, 0).round(4).tolist() for k, v in P_.items()},
       'fwer': {k: float(np.mean(v)) for k, v in N_.items()}, 'time': {k: float(np.mean(v)) for k, v in T_.items()}}
json.dump(out, open('cmp3.json', 'w'), indent=1); print(out)
