"""Typology revision: 3-class confusion matrices, macro-F1 and binary F1, same quarterly windows."""
import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from bh import multipletests
from scipy.stats import norm
from scenario import *
from geo import *
from run_all import prepare
REPS = int(ARGV[0]) if ARGV else 30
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

TYPES=['yangi','kuchayuvchi','barqaror','susayuvchi','uzilishli','fon']
def classify(Zw, E, W, P, c=None, rng=None, zthr=1.645, mkthr=1.96):
    n=Zw.shape[1]; H=np.zeros((4,n),bool)
    for q in range(4):
        yq=np.maximum(Zw[13*q:13*(q+1)].sum(0),0); Eq=E*yq.sum()/E.sum()
        H[q]=geohot(yq,Eq,W,rng,R=49,gamma=0.8,kappa=1.0,disp=c)[0]
    mk=np.array([mann_kendall(Zw[:52,i]) for i in range(n)])
    out=[]
    for i in range(n):
        h=H[:,i]; k=h.sum()
        if k==0: t='fon'
        elif h[3] and not h[:3].any(): t='yangi'
        elif h[3] and mk[i]>=mkthr: t='kuchayuvchi'
        elif (not h[3]) and mk[i]<=-mkthr: t='susayuvchi'
        elif k>=3 or (k==2 and h[3] and h[2]): t='barqaror'
        else: t='uzilishli'
        out.append(t)
    return np.array(out), H, mk

CL = ['emerging', 'persistent', 'clean']
MAP_OURS = {'yangi': 0, 'kuchayuvchi': 0, 'barqaror': 1, 'uzilishli': 1, 'susayuvchi': 1, 'fon': 2}
MAP_EHSA = {'new': 0, 'consecutive': 0, 'intensifying': 0, 'persistent': 1, 'sporadic': 1, 'oscillating': 1,
            'diminishing': 1, 'historical': 1, 'none': 2}
def f1s(C):
    f = []
    for k in range(3):
        tp = C[k, k]; p = tp / max(C[:, k].sum(), 1); r = tp / max(C[k].sum(), 1); f.append(2 * p * r / max(p + r, 1e-9))
    return f
R = {}; CONF = {}
for rep in range(REPS):
    rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    truth = np.full(len(sc['P']), 2); truth[[i for k, z in enumerate(sc['zones']) if k != EMERGE_Z for i in z]] = 1
    truth[sc['zones'][EMERGE_Z]] = 0
    preds = {'ours': np.array([MAP_OURS[t] for t in classify(d['Zw'], d['E'], sc['W'], sc['P'], c=None, rng=rng)[0]])}
    for nm, kw in [('ehsa_4w', dict()), ('ehsa_4w_fdr', dict(fdr=True)), ('ehsa_q', dict(step=13))]:
        preds[nm] = np.array([MAP_EHSA[t] for t in ehsa(d['Zw'], d['E'], sc['W'], **kw)])
    for nm, p in preds.items():
        C = np.zeros((3, 3), int)
        for a, b in zip(truth, p): C[a, b] += 1
        CONF[nm] = CONF.get(nm, 0) + C
        f = f1s(C); hot_t = truth < 2; hot_p = p < 2
        tp = (hot_t & hot_p).sum(); pr = tp / max(hot_p.sum(), 1); rc = tp / hot_t.sum()
        R.setdefault(nm, []).append(f + [np.mean(f), 2 * pr * rc / max(pr + rc, 1e-9)])
    print(rep, {k: round(np.mean(v, 0)[3], 3) for k, v in R.items()}, flush=True)
ci = lambda a: (1.96 * np.std(a, 0, ddof=1) / np.sqrt(len(a))).round(4).tolist()
out = {k: {'mean': np.mean(v, 0).round(4).tolist(), 'ci': ci(np.array(v)), 'labels': ['F1_em', 'F1_pers', 'F1_clean', 'macroF1', 'F1_hot_vs_clean']} for k, v in R.items()}
out['confusion'] = {k: v.tolist() for k, v in CONF.items()}
for nm in ['ehsa_4w', 'ehsa_4w_fdr', 'ehsa_q']:
    dl = np.array(R['ours']) - np.array(R[nm]); out['diff_ours_minus_' + nm] = {'mean': dl.mean(0).round(4).tolist(), 'ci': ci(dl)}
json.dump(out, open('rev_out/cls.json', 'w'), indent=1); print(json.dumps(out, indent=1))
