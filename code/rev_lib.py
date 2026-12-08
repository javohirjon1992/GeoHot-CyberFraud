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


# ======================================================================
# Revision (2026-12): dispersion-aware baselines, full-pipeline parametric bootstrap,
# correlated reporting, exact ranking certificate, Clopper-Pearson intervals.
# ======================================================================
from scipy.stats import beta as _beta, gamma as _G
from scipy.special import xlogy
from run_all import PIS
import scenario as SCN


def cp_interval(k, n, a=0.05):
    lo = 0.0 if k == 0 else _beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else _beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def eff(y, E, c):
    E = E * y.sum() / E.sum(); c = np.maximum(c, 1.0)
    return y / c, E / c


def kulldorff_nb(y, E, pts, rng, pmax=0.2, R=99, alpha=0.05, kmax=30):
    """Overdispersion-adjusted circular scan: quasi-Poisson LLR (divided by the Pearson
    dispersion) and Monte Carlo replicates from a negative binomial (Gamma-Poisson) null."""
    E = E * y.sum() / E.sum(); n = len(y)
    phi = max(float(((y - E) ** 2 / E).sum() / (n - 1)), 1.0)
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    order = np.argsort(D, 1)[:, :kmax]
    ce = np.cumsum(E[order], 1); ok = ce <= pmax * E.sum()
    def scan(yy):
        cy = np.cumsum(yy[order], 1)
        L = llr(cy, ce * yy.sum() / E.sum(), yy.sum()) / phi; L[~ok] = 0; return L
    L = scan(y)
    shape = E / max(phi - 1, 1e-6)  # Var = E + E^2/shape = phi*E
    mx = np.array([scan(rng.poisson(rng.gamma(shape, E / shape)).astype(float)).max() for _ in range(R)])
    hot = np.zeros(n, bool); used = np.zeros(n, bool)
    for idx in np.argsort(-L, axis=None)[:2000]:
        c_, k = divmod(idx, kmax)
        if L[c_, k] <= 0: break
        if (1 + (mx >= L[c_, k]).sum()) / (R + 1) > alpha: break
        mem = order[c_, :k + 1]
        if used[mem].any(): continue
        hot[mem] = True; used[mem] = True
    return hot, L.max(1)


# ---------------------------------------------------------------- GeoHot internals
def geohot_search(y, E, W, n_seeds=20, Kmax=20, pmax=0.2, gamma=0.8, kappa=1.0):
    """y, E already effective counts with E scaled to sum(y)."""
    t, _, ab = eb_smooth(y, E)
    z = gi_star(t, W)
    seeds = np.argsort(-z)[:n_seeds]
    return greedy_zones(y, E, W, seeds, Kmax, pmax, ab, gamma, kappa), z


def geohot_from_null(y, E, W, c, maxnull, q=0.05, **kw):
    """GeoHot decision given an externally simulated null distribution of the maximum statistic."""
    ye, Ee = eff(y, E, c)
    zones, z = geohot_search(ye, Ee, W, **kw)
    T0 = np.array([zz[0] for zz in zones]); R = len(maxnull)
    p = (1 + (np.asarray(maxnull)[None, :] >= T0[:, None]).sum(1)) / (R + 1)
    o = np.argsort(p); m = len(p); thr = q * np.arange(1, m + 1) / m
    passed = p[o] <= thr
    kmax = np.max(np.flatnonzero(passed)) + 1 if passed.any() else 0
    hot = np.zeros(len(y), bool)
    for k in sorted(o[:kmax], key=lambda k: -zones[k][0]):
        Zl = zones[k][1]
        if zones[k][0] <= 0 or hot[Zl].any(): continue
        hot[Zl] = True
    score = np.zeros(len(y))
    for k, (v, Zl) in enumerate(zones):
        score[Zl] = np.maximum(score[Zl], v * (p[k] <= q))
    return hot, score + 1e-3 * z, float(T0.max())


# ---------------------------------------------------------------- observation models
def observe_fast(Yt, Ms, rng, base, q_rep=None, weeks=None):
    """Vectorised three-source observation; q_rep<1 gives correlated reporting:
    an incident is 'reportable' with prob q_rep and then detected by source s with prob pi_s/q_rep."""
    T, n = Yt.shape if weeks is None else (weeks, Yt.shape[1])
    Yt = Yt[:T].astype(np.int64)
    rep = Yt if q_rep is None else rng.binomial(Yt, q_rep)
    Zs, fs = [], []
    for (name, pi, acc, phi), M in zip(SCN.SOURCES, Ms):
        p = pi if q_rep is None else pi / q_rep
        det = rng.binomial(rep, p)
        Z = np.empty((T, n))
        for t in range(T):
            Z[t] = rng.multinomial(det[t], M.T).sum(0)
        Z += rng.poisson(phi * base, (T, n))
        Zs.append(Z); fs.append(np.full(n, phi * base))
    return Zs, fs


class Pipeline:
    """Enrichment -> dispersion -> GLM -> effective counts with precomputed inverses."""
    def __init__(self, Ms, X, P, weeks=52):
        self.Ms = Ms; self.Minv = [np.linalg.inv(M) for M in Ms]; self.X = X; self.P = P; self.weeks = weeks

    def enrich(self, Z, fs, project=True):
        ests = np.array([Mi @ (z - f) / p for Mi, z, f, p in zip(self.Minv, Z, fs, PIS)])
        y0 = np.maximum(ests.mean(0), 0)
        v = np.array([(Mi ** 2) @ np.maximum(p * (M @ y0) + f, 1.0) / p ** 2
                      for M, Mi, p, f in zip(self.Ms, self.Minv, PIS, fs)])
        w = (1 / v) / (1 / v).sum(0); y = (w * ests).sum(0); V = 1 / (1 / v).sum(0)
        return (np.maximum(y, 0) if project else y), V

    def run(self, Zs, fs):
        wk = self.weeks
        Za = [Z[:wk].sum(0) for Z in Zs]; fa = [f * wk for f in fs]
        yh, V = self.enrich(Za, fa)
        # weekly enrichment is linear: apply inverses to all weeks at once
        ests = np.array([(Mi @ (Z[:wk] - f).T).T / p for Mi, Z, f, p in zip(self.Minv, Zs, fs, PIS)])
        ests_m = np.maximum(ests.mean(0), 0)
        v = np.array([((Mi ** 2) @ np.maximum(p * (M @ ests_m.T) + f[:, None], 1.0)).T / p ** 2
                      for M, Mi, p, f in zip(self.Ms, self.Minv, PIS, fs)])
        w = (1 / v) / (1 / v).sum(0); Zw = (w * ests).sum(0)
        phi = block_dispersion(Zw)
        de = V / np.maximum(yh, 1); c = phi * de / np.median(de)
        E, b = poisson_glm(yh, self.P, self.X)
        return dict(yh=yh, V=V, Zw=Zw, phi=phi, c=c, E=E)


def calibrate_and_bootstrap(d, sc, rng, B=99, kgrid=(0.5, 1, 2, 4, 8, 16, 64, 256), n_cal=2, **kw):
    """Full-pipeline parametric bootstrap under H0 (Section 3.3, revised Theorem 3).
    Null: true weekly counts y_ti ~ Poisson(m_i G_bi), G_bi ~ Gamma(k,1/k) constant within the
    dispersion blocks, m_i = E_i/52 (covariate-adjusted expectation fitted on the data).
    k is calibrated by simulated moments so that the pipeline dispersion matches the observed one.
    Each replicate repeats observation (coverage, misallocation, false reports), enrichment,
    dispersion estimation, GLM, effective counts and the complete GeoHot search."""
    Ms = d['Ms']; X = np.column_stack([(sc['dig'] - sc['dig'].mean()) / sc['dig'].std(), sc['eld']])
    pipe = Pipeline(Ms, X, sc['P'])
    E = d['E'] * d['yh'].sum() / d['E'].sum(); m = E / 52.0
    base = float(np.mean([f.mean() / s[3] for f, s in zip(d['fs'], SCN.SOURCES)]))
    n = len(m)
    def sim(k):
        G = rng.gamma(k, 1 / k, (4, n)) if np.isfinite(k) else np.ones((4, n))
        Yt = rng.poisson(m[None, :] * np.repeat(G, 13, 0))
        Zs, fs = observe_fast(Yt, Ms, rng, base)
        return pipe.run(Zs, fs)
    # calibration of k
    phis = []
    for k in kgrid:
        phis.append(np.mean([sim(k)['phi'] for _ in range(n_cal)]))
    phis = np.array(phis); lk = np.log(kgrid)
    o = np.argsort(phis)
    k_hat = float(np.exp(np.interp(d['phi'], phis[o], lk[o])))
    maxnull = np.empty(B)
    for b in range(B):
        r = sim(k_hat)
        ye, Ee = eff(r['yh'], r['E'], r['c'])
        zones, _ = geohot_search(ye, Ee, sc['W'], **kw)
        maxnull[b] = max(zz[0] for zz in zones)
    return maxnull, k_hat, phis


# ---------------------------------------------------------------- exact ranking certificate
def worst_case_margin(w, D, r):
    """Exact minimum of (w')^T d over {w' >= 0, sum w' = 1, ||w'-w||_1 <= r} for each row d of D
    (the LP of the reviewer), solved in closed form: move mass r/2 from the coordinates with the
    largest d (at most w_k each) to the coordinate with the smallest d. Returns (min value, witness)."""
    m, K = D.shape
    base = D @ w
    kmin = np.argmin(D, 1)
    order = np.argsort(-D, 1)
    val = base.copy(); W2 = np.tile(w, (m, 1))
    budget = np.full(m, r / 2)
    for j in range(K):
        k = order[:, j]
        take = np.minimum(budget, w[k]) * (k != kmin)
        gain = take * (D[np.arange(m), k] - D[np.arange(m), kmin])
        val -= gain; budget -= take
        W2[np.arange(m), k] -= take; W2[np.arange(m), kmin] += take
    return val, W2
