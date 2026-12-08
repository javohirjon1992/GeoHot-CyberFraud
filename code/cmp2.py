"""V1 (tasniflash mezonlari) qiyosi: Esri Emerging Hot Spot Analysis (EHSA) mantig'i."""
import numpy as np, json
from bh import multipletests
from scipy.stats import norm
from scenario import *
from geo import *
from run_all import prepare

def ehsa(Zw, E, W, step=4, weeks=52, fdr=False):
    S = weeks // step; n = Zw.shape[1]; Z = np.zeros((S, n))
    for s in range(S):
        ys = np.maximum(Zw[s * step:(s + 1) * step].sum(0), 0); Es = E * ys.sum() / E.sum()
        Z[s] = gi_star(ys / Es, W)
    if fdr:
        H = np.zeros((S, n), bool); C = np.zeros((S, n), bool)
        for s in range(S):
            p = 2 * norm.sf(np.abs(Z[s])); rej = multipletests(p, 0.05, 'fdr_bh')[0]
            H[s] = rej & (Z[s] > 0); C[s] = rej & (Z[s] < 0)
    else:
        H = Z > 1.96; C = Z < -1.96
    mk = np.array([mann_kendall(Z[:, i]) for i in range(n)])
    cat = []
    for i in range(n):
        h, c = H[:, i], C[:, i]; share = h.mean()
        if not h.any(): cat.append('none'); continue
        if share >= 0.9 and not h[-1]: cat.append('historical'); continue
        if not h[-1]: cat.append('none'); continue
        if share >= 0.9:
            cat.append('intensifying' if mk[i] >= 1.96 else 'diminishing' if mk[i] <= -1.96 else 'persistent'); continue
        if not h[:-1].any(): cat.append('new'); continue
        run = 0
        for v in h[::-1]:
            if v: run += 1
            else: break
        if not h[:S - run].any(): cat.append('consecutive'); continue
        cat.append('oscillating' if c.any() else 'sporadic')
    return np.array(cat)

EM_OK = {'new', 'consecutive', 'intensifying'}
PERS_OK = {'persistent', 'sporadic', 'oscillating', 'intensifying', 'diminishing'}
res = {}
for rep in range(30):
    rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    ez = sc['zones'][EMERGE_Z]; pers = [i for k, z in enumerate(sc['zones']) if k != EMERGE_Z for i in z]; non = np.flatnonzero(~sc['truth'])
    for nm, kw in [('ehsa', dict()), ('ehsa_fdr', dict(fdr=True)), ('ehsa_q', dict(step=13))]:
        c = ehsa(d['Zw'], d['E'], sc['W'], **kw)
        res.setdefault(nm, []).append([np.isin(c[ez], list(EM_OK)).mean(), np.isin(c[pers], list(PERS_OK)).mean(), (c[non] == 'none').mean(),
                                       (c[ez] == 'new').mean()])
    print(rep, flush=True)
out = {k: np.mean(v, 0).round(4).tolist() for k, v in res.items()}
json.dump(out, open('cmp2.json', 'w'), indent=1); print(out)
