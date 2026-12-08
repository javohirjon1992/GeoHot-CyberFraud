"""Ranking certificates (revision): exact LP certificate vs Theorem 4 vs Monte Carlo, 30 replicates."""
import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scipy.optimize import linprog
from scenario import *
from geo import *
from run_all import prepare
from rev_lib import worst_case_margin
REPS = int(ARGV[0]) if ARGV else 30
A = np.array([[1, 2, 3, 3], [1/2, 1, 2, 2], [1/3, 1/2, 1, 1], [1/3, 1/2, 1, 1]])

def lp_min(w, d, r):
    K = len(w)  # variables w' (K) and t (K) with |w'-w| <= t
    c = np.r_[d, np.zeros(K)]
    Aub = np.block([[np.eye(K), -np.eye(K)], [-np.eye(K), -np.eye(K)], [np.zeros((1, K)), np.ones((1, K))]])
    bub = np.r_[w, -w, r]
    res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=np.r_[np.ones(K), np.zeros(K)][None], b_eq=[1], bounds=[(0, None)] * (2 * K))
    return res.fun

out = {}; check = []
for rep in range(REPS):
    rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    P = sc['P']; c = d['c']; W = sc['W']; yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum()
    def ebr(yv):
        Ex = En * yv.sum() / En.sum(); t_, _, _ = eb_smooth(yv / c, Ex / c); return t_ * Ex / P
    th = ebr(yh); y26 = np.maximum(d['Zw'][26:52].sum(0), 0); th26 = ebr(y26)
    gz_t = np.clip(gi_star(th26, W), -3, 5)
    mk = np.array([mann_kendall(d['Zw'][26:52, i]) for i in range(len(yh))])
    vul = 0.5 * minmax(sc['dig']) + 0.5 * minmax(sc['eld'])
    X0 = np.column_stack([minmax(th), minmax(gz_t), minmax(mk), vul])
    we = entropy_weights(X0); wa, _ = ahp_weights(A); w0 = 0.5 * we + 0.5 * wa
    n = len(X0); iu = np.triu_indices(n, 1)
    R0 = X0 @ w0; D = X0[iu[0]] - X0[iu[1]]; Dl = R0[iu[0]] - R0[iu[1]]; sg = np.sign(Dl); rho = D.max(1) - D.min(1)
    Do = D * sg[:, None]  # oriented so that current margin is positive
    if rep == 0:
        idx = rng.choice(len(Do), 300, replace=False)
        for r in [0.1, 0.2]:
            g, _ = worst_case_margin(w0, Do[idx], r)
            l = np.array([lp_min(w0, Do[i], r) for i in idx])
            check.append(float(np.abs(g - l).max()))
    for kap in [100, 500]:
        FL = []; d1 = []
        for _ in range(300):
            w2 = rng.dirichlet(kap * w0); d1.append(np.abs(w2 - w0).sum())
            R2 = X0 @ w2; FL.append(np.sign(R2[iu[0]] - R2[iu[1]]) != sg)
        d1 = np.array(d1); r = float(np.quantile(d1, 0.95))
        flips = np.any(np.array(FL)[d1 <= r], 0)
        thm = np.abs(Dl) > rho * r / 2
        val, wit = worst_case_margin(w0, Do, r)
        exact = val > 0
        rev = (~exact)  # reversible pairs (witness weights exist)
        # witnesses verified: margin under witness weights is <= 0
        wit_ok = float(np.all((wit[rev] * Do[rev]).sum(1) <= 1e-12)) if rev.any() else 1.0
        o = out.setdefault(str(kap), {k: [] for k in ['radius', 'mc_stable', 'thm4', 'exact', 'thm4_but_flip', 'mc_stable_reversible', 'exact_minus_thm4', 'witness_ok']})
        o['radius'].append(r); o['mc_stable'].append(float((~flips).mean())); o['thm4'].append(float(thm.mean()))
        o['exact'].append(float(exact.mean())); o['thm4_but_flip'].append(int((thm & flips).sum()))
        o['mc_stable_reversible'].append(float((rev & ~flips).sum() / max((~flips).sum(), 1)))
        o['exact_minus_thm4'].append(float((exact & ~thm).mean())); o['witness_ok'].append(wit_ok)
    print(rep, flush=True)
res = {k: {m: [float(np.mean(v)), float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v)))] for m, v in o.items()} for k, o in out.items()}
res['rep0'] = {k: {m: v[0] for m, v in o.items()} for k, o in out.items()}
res['lp_check_maxabsdiff'] = check
json.dump(res, open('rev_out/rank.json', 'w'), indent=1); print(json.dumps(res, indent=1))
