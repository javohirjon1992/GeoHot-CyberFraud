"""Tables 2-3 revision: 100 replicates, paired differences, EM to a convergence tolerance,
cost of bootstrap variances for EM."""
import numpy as np, json, sys, time
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scipy.stats import spearmanr
from scenario import *
from geo import *
from run_all import prepare, PIS
def local_eb(y, E, W):
    """Marshall (1991) lokal empirik Bayes."""
    n = len(y); r = y / E; out = np.empty(n)
    for i in range(n):
        Nb = np.r_[i, np.flatnonzero(W[i])]
        m = y[Nb].sum() / E[Nb].sum()
        v = (E[Nb] * (r[Nb] - m) ** 2).sum() / E[Nb].sum() - m / E[Nb].mean()
        v = max(v, 0.0)
        out[i] = m + (r[i] - m) * (v / (v + m / E[i])) if v > 0 else m
    return out

REPS = int(ARGV[0]) if ARGV else 100

def em_tol(Za, Ms, pis, fa, tol=1e-6, maxit=5000):
    y = np.maximum(sum(Za) / sum(pis), 1.0)
    for it in range(maxit):
        num = np.zeros_like(y); den = 0.0
        for z, M, p, f in zip(Za, Ms, pis, fa):
            mu = p * (M @ y) + f; num += p * (M.T @ (z / np.maximum(mu, 1e-9))); den += p
        y2 = y * num / den
        if np.abs(y2 - y).sum() / y.sum() < tol: return y2, it + 1
        y = y2
    return y, maxit

R = {}
for rep in range(REPS):
    rng = np.random.default_rng(1000 + rep)
    sc = make_scenario(rng); d = prepare(sc, rng)
    ytrue = sc['Yt'][:52].sum(0).astype(float); P = sc['P']
    t = time.perf_counter(); yem, it = em_tol(d['Za'], d['Ms'], PIS, d['fa']); tem = time.perf_counter() - t
    t = time.perf_counter(); yp, _, V = enrich(d['Za'], d['Ms'], PIS, d['fa'], return_var=True); tp = time.perf_counter() - t
    for k, v, tt in [('naive', sum(d['Za']), 0.0), ('em', yem, tem), ('proposed', yp, tp)]:
        R.setdefault('enr_' + k, []).append([np.abs(v - ytrue).sum() / ytrue.sum(), spearmanr(v / P, ytrue / P)[0], tt * 1000])
    R.setdefault('em_iters', []).append(it)
    if rep < 10:  # EM variances by parametric bootstrap, B = 100
        t = time.perf_counter(); B = []
        for b in range(100):
            Zb = [rng.poisson(np.maximum(p * (M @ yem) + f, 0)) for M, p, f in zip(d['Ms'], PIS, d['fa'])]
            B.append(em_tol(Zb, d['Ms'], PIS, d['fa'])[0])
        R.setdefault('em_boot_time_s', []).append(time.perf_counter() - t)
        R.setdefault('em_boot_vs_proposed_var', []).append(float(np.median(np.var(B, 0) / V)))
    true_rate = sc['target'][:52].sum(0) / P
    yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum(); c = d['c']
    est = {'raw': yh / P, 'eb_global': eb_smooth(yh, En)[0] * En / P, 'eb_local': local_eb(yh, En, sc['W']) * En / P,
           'eb_effective': eb_smooth(yh / c, En / c)[0] * En / P}
    small = P < np.quantile(P, 0.25)
    for k, v in est.items():
        e = (v - true_rate) / true_rate
        R.setdefault('sm_' + k, []).append([np.sqrt((e ** 2).mean()), np.sqrt((e[small] ** 2).mean())])
    if rep % 10 == 0: print(rep, flush=True)
ci = lambda a: (1.96 * np.std(a, 0, ddof=1) / np.sqrt(len(a))).round(4).tolist()
out = {k: {'mean': np.mean(v, 0).round(4).tolist(), 'ci': ci(np.array(v, float))} for k, v in R.items()}
for a, b in [('enr_proposed', 'enr_em'), ('sm_eb_effective', 'sm_eb_local'), ('sm_eb_effective', 'sm_eb_global')]:
    dl = np.array(R[a], float) - np.array(R[b], float)
    out[f'diff_{a}_minus_{b}'] = {'mean': dl.mean(0).round(4).tolist(), 'ci': ci(dl), 'share_better': (dl < 0).mean(0).round(3).tolist()}
json.dump(out, open('rev_out/tab.json', 'w'), indent=1); print(json.dumps(out, indent=1))
