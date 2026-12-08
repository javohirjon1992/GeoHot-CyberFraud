"""V1 qiyosi: boyitish (EM-dekonvolyutsiya bilan) va silliqlash (Marshall global/lokal EB bilan)."""
import numpy as np, json, time
from scipy.stats import spearmanr
from scenario import *
from geo import *
from run_all import prepare, PIS

def em_deconv(Za, Ms, pis, fa, iters=500):
    """Puasson teskari masala uchun ML-EM (Shepp-Vardi / Richardson-Lucy) - mavjud yechim."""
    y = np.maximum(sum(Za) / sum(pis), 1.0)
    for _ in range(iters):
        num = np.zeros_like(y); den = 0.0
        for z, M, p, f in zip(Za, Ms, pis, fa):
            mu = p * (M @ y) + f
            num += p * (M.T @ (z / np.maximum(mu, 1e-9))); den += p
        y = y * num / den
    return y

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

R = {}
for rep in range(30):
    rng = np.random.default_rng(1000 + rep)
    sc = make_scenario(rng); d = prepare(sc, rng)
    ytrue = sc['Yt'][:52].sum(0).astype(float); P = sc['P']
    t = time.time(); yem = em_deconv(d['Za'], d['Ms'], PIS, d['fa']); tem = time.time() - t
    t = time.time(); from geo import enrich; yp, _ = enrich(d['Za'], d['Ms'], PIS, d['fa']); tp = time.time() - t
    for k, v, tt in [('naive', sum(d['Za']), 0.0), ('em', yem, tem), ('proposed', yp, tp)]:
        R.setdefault('enr_' + k, []).append([np.abs(v - ytrue).sum() / ytrue.sum(), spearmanr(v / P, ytrue / P)[0], tt])
    # silliqlash: haqiqiy daraja
    true_rate = sc['target'][:52].sum(0) / P
    yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum(); c = d['c']
    est = {'raw': yh / P,
           'eb_global': eb_smooth(yh, En)[0] * En / P,
           'eb_local': local_eb(yh, En, sc['W']) * En / P,
           'eb_effective': eb_smooth(yh / c, En / c)[0] * En / P}
    small = P < np.quantile(P, 0.25)
    for k, v in est.items():
        e = (v - true_rate) / true_rate
        R.setdefault('sm_' + k, []).append([np.sqrt((e ** 2).mean()), np.sqrt((e[small] ** 2).mean()), spearmanr(v, true_rate)[0]])
    print(rep, flush=True)
out = {k: np.mean(v, 0).round(4).tolist() for k, v in R.items()}
out.update({k + '_sd': np.std(v, 0).round(4).tolist() for k, v in R.items()})
json.dump(out, open('cmp1.json', 'w'), indent=1); print(json.dumps(out, indent=1))
