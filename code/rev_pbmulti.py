"""Same full-pipeline parametric-bootstrap calibration applied to every search (circular, FlexScan, ULS, GeoHot)."""
import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import scenario as SCN
from scenario import make_scenario
from geo import *
from run_all import prepare, GH, F
from rev_lib import *
from sklearn.metrics import roc_auc_score
mode, start, stride, total = ARGV[0], int(ARGV[1]), int(ARGV[2]), int(ARGV[3])

class Circ:
    def __init__(s, pts, E, pmax=0.2, kmax=30):
        D = np.linalg.norm(pts[:, None] - pts[None], axis=2); s.order = np.argsort(D, 1)[:, :kmax]; s.kmax = kmax; s.pmax = pmax
    def stat(s, y, E):
        cy = np.cumsum(y[s.order], 1); ce = np.cumsum(E[s.order], 1)
        L = llr(cy, ce, y.sum()); L[ce > s.pmax * E.sum()] = 0; return L
    def decide(s, L, mx, alpha=0.05):
        n = L.shape[0]; hot = np.zeros(n, bool); R = len(mx)
        for idx in np.argsort(-L, axis=None)[:2000]:
            c_, k = divmod(idx, s.kmax)
            if L[c_, k] <= 0 or (1 + (mx >= L[c_, k]).sum()) / (R + 1) > alpha: break
            mem = s.order[c_, :k + 1]
            if hot[mem].any(): continue
            hot[mem] = True
        return hot, L.max(1)

class Flex:
    def __init__(s, W, pts, pmax=0.2):
        s.zones, s.Zm = flex_zones(W, pts); s.pmax = pmax
    def stat(s, y, E):
        ez = s.Zm @ E; L = llr(s.Zm @ y, ez, y.sum()); L[ez > s.pmax * E.sum()] = 0; return L
    def decide(s, L, mx, alpha=0.05):
        n = s.Zm.shape[1]; hot = np.zeros(n, bool); R = len(mx)
        for k in np.argsort(-L):
            if L[k] <= 0 or (1 + (mx >= L[k]).sum()) / (R + 1) > alpha: break
            Z = list(s.zones[k])
            if hot[Z].any(): continue
            hot[Z] = True
        sc_ = np.zeros(n)
        for k in np.argsort(-L)[:500]:
            for i in s.zones[k]: sc_[i] = max(sc_[i], L[k])
        return hot, sc_

class ULS:
    def __init__(s, W, pmax=0.2):
        s.W = W; s.pmax = pmax
    def cands(s, y, E):
        r = y / E; out = set()
        for t in np.unique(r)[::-1][:80]:
            idx = np.flatnonzero(r >= t)
            k, lab = connected_components(sparse.csr_matrix(s.W[np.ix_(idx, idx)]), directed=False)
            for c in range(k): out.add(tuple(idx[lab == c]))
        return list(out)
    def stat(s, y, E):
        zs = s.cands(y, E); s.last = zs
        return np.array([llr(y[list(z)].sum(), E[list(z)].sum(), y.sum()) if E[list(z)].sum() <= s.pmax * E.sum() else 0 for z in zs])
    def decide(s, L, mx, alpha=0.05):
        zs = s.last; n = s.W.shape[0]; hot = np.zeros(n, bool); R = len(mx)
        for k in np.argsort(-L):
            if L[k] <= 0 or (1 + (mx >= L[k]).sum()) / (R + 1) > alpha: break
            Z = list(zs[k])
            if hot[Z].any(): continue
            hot[Z] = True
        sc_ = np.zeros(n)
        for k in np.argsort(-L)[:300]:
            for i in zs[k]: sc_[i] = max(sc_[i], L[k])
        return hot, sc_

def pb_replicates(d, sc, rng, B=99, kgrid=(0.5, 1, 2, 4, 8, 16, 64, 256), n_cal=2):
    Ms = d['Ms']; X = np.column_stack([(sc['dig'] - sc['dig'].mean()) / sc['dig'].std(), sc['eld']])
    pipe = Pipeline(Ms, X, sc['P']); E = d['E'] * d['yh'].sum() / d['E'].sum(); m = E / 52.0
    base = float(np.mean([f.mean() / s[3] for f, s in zip(d['fs'], SCN.SOURCES)])); n = len(m)
    def sim(k):
        G = rng.gamma(k, 1 / k, (4, n)); Yt = rng.poisson(m[None, :] * np.repeat(G, 13, 0))
        Zs, fs = observe_fast(Yt, Ms, rng, base); return pipe.run(Zs, fs)
    phis = np.array([np.mean([sim(k)['phi'] for _ in range(n_cal)]) for k in kgrid]); o = np.argsort(phis)
    k_hat = float(np.exp(np.interp(d['phi'], phis[o], np.log(kgrid)[o])))
    out = []
    for b in range(B):
        r = sim(k_hat); ye, Ee = eff(r['yh'], r['E'], r['c']); out.append((ye, Ee * ye.sum() / Ee.sum()))
    return out

rows = []
for rep in range(start, total, stride):
    rng = np.random.default_rng((5000 if mode == 'null' else 1000) + rep)
    sc = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=0.0) if mode == 'null' else make_scenario(rng)
    d = prepare(sc, rng); W = sc['W']
    ye, Ee = eff(d['yh'], d['E'], d['c']); Ee = Ee * ye.sum() / Ee.sum()
    reps = pb_replicates(d, sc, rng)
    meths = {'circ_pb': Circ(sc['pts'], Ee), 'flex_pb': Flex(W, sc['pts']), 'uls_pb': ULS(W)}
    res = {'rep': rep}
    for nm, M in meths.items():
        mx = np.array([M.stat(a, b).max() for a, b in reps])
        L = M.stat(ye, Ee); h, s_ = M.decide(L, mx)
        res[nm] = bool(h.any()) if mode == 'null' else F(h, sc['truth']) + [float(roc_auc_score(sc['truth'], s_))]
    mx = np.array([max(z[0] for z in geohot_search(a, b, W, **GH)[0]) for a, b in reps])
    h, s_, _ = geohot_from_null(d['yh'], d['E'], W, d['c'], mx, **GH)
    res['geohot_pb'] = bool(h.any()) if mode == 'null' else F(h, sc['truth']) + [float(roc_auc_score(sc['truth'], s_))]
    rows.append(res); json.dump(rows, open(f'rev_out/pbm_{mode}_{start}.json', 'w'))
    print(mode, rep, {k: v for k, v in res.items() if k != 'rep'}, flush=True)
