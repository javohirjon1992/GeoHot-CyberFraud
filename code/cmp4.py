"""V3 qiyosi: TOPSIS, PCA (OECD), CRITIC, geometrik agregatsiya; Monte-Karlo sezgirlik tahlili va 3.5-teorema."""
import numpy as np, json, time, pickle
from scipy.stats import spearmanr
from scenario import *
from geo import *
from run_all import prepare

def topsis(X, w):
    V = X * w; best, worst = V.max(0), V.min(0)
    dp = np.sqrt(((V - best) ** 2).sum(1)); dm = np.sqrt(((V - worst) ** 2).sum(1))
    return dm / (dp + dm + 1e-12)

def pca_w(X):
    Z = (X - X.mean(0)) / X.std(0); C = np.corrcoef(Z.T); vals, vecs = np.linalg.eigh(C)
    o = np.argsort(vals)[::-1]; vals, vecs = vals[o], vecs[:, o]
    keep = vals > 1 if (vals > 1).sum() else np.r_[True, np.zeros(len(vals) - 1, bool)]
    L2 = vecs[:, keep] ** 2; ev = vals[keep] / vals[keep].sum()
    w = (L2 / L2.sum(0)) @ ev
    return w / w.sum()

def critic(X):
    s = X.std(0); R = np.corrcoef(X.T); c = s * (1 - R).sum(0); return c / c.sum()

res = {}
A = np.array([[1, 2, 3, 3], [1/2, 1, 2, 2], [1/3, 1/2, 1, 1], [1/3, 1/2, 1, 1]])
for rep in range(30):
    rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
    P = sc['P']; c = d['c']; W = sc['W']; yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum()
    def ebr(yv):
        Ex = En * yv.sum() / En.sum(); t_, _, _ = eb_smooth(yv / c, Ex / c); return t_ * Ex / P
    th = ebr(yh); y26 = np.maximum(d['Zw'][26:52].sum(0), 0); th26 = ebr(y26)
    gz_t = np.clip(gi_star(th26, W), -3, 5)
    mk = np.array([mann_kendall(d['Zw'][26:52, i]) for i in range(len(yh))])
    vul = 0.5 * minmax(sc['dig']) + 0.5 * minmax(sc['eld'])
    Xi = np.column_stack([minmax(th), minmax(gz_t), minmax(mk), vul])
    we = entropy_weights(Xi); wa, _ = ahp_weights(A); wc = 0.5 * we + 0.5 * wa
    target = sc['target'][52:60].sum(0) / P
    top = set(np.argsort(-target)[:20]); ez = set(sc['zones'][EMERGE_Z])
    V = {'hki': Xi @ wc, 'topsis': topsis(Xi, we), 'pca': Xi @ pca_w(Xi), 'critic': Xi @ critic(Xi),
         'geometric': np.exp(np.log(Xi + 0.01) @ wc)}
    for k, v in V.items():
        o = set(np.argsort(-v)[:20])
        res.setdefault(k, []).append([spearmanr(v, target)[0], len(o & top) / 20, len(o & ez) / len(ez)])
    if rep == 0: X0, w0 = Xi, wc
    print(rep, flush=True)
out = {k: np.mean(v, 0).round(4).tolist() for k, v in res.items()}

# ---- Monte-Karlo sezgirlik tahlili va teorema (bir realizatsiya)
rng = np.random.default_rng(3); n = len(X0); iu = np.triu_indices(n, 1)
R0 = X0 @ w0; D = X0[iu[0]] - X0[iu[1]]; Dl = R0[iu[0]] - R0[iu[1]]; sg = np.sign(Dl); rho = D.max(1) - D.min(1)
MC = {}
for kap in [100, 500]:
    t = time.time(); FL = []; d1 = []
    for _ in range(300):
        w2 = rng.dirichlet(kap * w0); d1.append(np.abs(w2 - w0).sum())
        R2 = X0 @ w2; FL.append(np.sign(R2[iu[0]] - R2[iu[1]]) != sg)
    tmc = time.time() - t
    r = float(np.quantile(d1, 0.95)); d1 = np.array(d1)
    flips = np.any(np.array(FL)[d1 <= r], 0)
    t = time.time(); guar = np.abs(Dl) > rho * r / 2; tth = time.time() - t
    # eng yomon holat: ||delta||_1<=r, sum delta=0 bo'lganda maksimal teskari siljish = r*rho/2 (nomanfiylik cheklovi hisobga olinmagan);
    # nomanfiylikni hisobga olgan holda aniq LP: delta_k >= -w_k
    worst = np.zeros(len(Dl), bool)
    for idx in np.flatnonzero(~flips & ~guar):
        dd = -D[idx] * sg[idx]  # tartibni buzish yo'nalishi
        kmax, kmin = np.argmax(dd), np.argmin(dd)
        step = min(r / 2, w0[kmin])  # kmin dan olib kmax ga berish
        worst[idx] = step * (dd[kmax] - dd[kmin]) > abs(Dl[idx])
    MC[str(kap)] = dict(radius=round(r, 4), mc_stable=float((~flips).mean()), guaranteed=float(guar.mean()),
                        guaranteed_but_flipped=int((guar & flips).sum()),
                        mc_stable_but_flippable=float(worst.sum() / max((~flips).sum(), 1)),
                        t_mc=round(tmc, 3), t_theorem=round(tth, 4))
out['robust'] = MC
json.dump(out, open('cmp4.json', 'w'), indent=1); print(json.dumps(out, indent=1))
