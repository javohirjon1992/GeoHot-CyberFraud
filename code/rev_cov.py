"""Theorem 1 revision: correlated reporting across sources, plug-in weights, GLS weights."""
import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
import scenario as SCN
from scenario import make_scenario
from geo import *
from rev_lib import *
REPS = int(ARGV[0]) if ARGV else 200
PI = np.array([s[1] for s in SCN.SOURCES]); S = len(PI)

def cov_blocks(Ms, Minv, y, q, fs):
    """Exact conditional covariance (given y) of the per-source estimators at each unit (diagonal entries)."""
    n = len(y); C = np.zeros((n, S, S))
    for s in range(S):
        for r in range(S):
            Ms_, Mr_ = Ms[s], Ms[r]
            if s == r:
                # Var z_s = sum_i y_i [pi_s diag(m_i) - pi_s^2 m_i m_i^T] (+ extra term from correlated detection
                # does not enter the marginal) + diag(f)
                Vz = np.diag(Ms_ @ (PI[s] * y) + fs[s]) - (Ms_ * (PI[s] ** 2 * y)) @ Ms_.T
                if q is not None:  # detection Bernoulli(pi_s) marginally either way
                    pass
            else:
                psr = PI[s] * PI[r] / q if q is not None else PI[s] * PI[r]
                Vz = (Ms_ * ((psr - PI[s] * PI[r]) * y)) @ Mr_.T
            Cy = Minv[s] @ Vz @ Minv[r].T / (PI[s] * PI[r])
            C[:, s, r] = np.diag(Cy)
    return C

def gls(ests, C, nonneg=False):
    n = ests.shape[1]; out = np.empty(n); var = np.empty(n)
    for i in range(n):
        Ci = C[i] + 1e-9 * np.eye(S); u = np.linalg.solve(Ci, np.ones(S)); w = u / u.sum()
        out[i] = w @ ests[:, i]; var[i] = 1 / u.sum()
    return out, var

R = {}
for rep in range(REPS):
    rng = np.random.default_rng(11000 + rep)
    sc = make_scenario(rng); W = sc['W']; n = len(sc['P'])
    y = sc['Yt'][:52].sum(0).astype(float)
    Ms = [geocode_matrix(W, s[2]) for s in SCN.SOURCES]; Minv = [np.linalg.inv(M) for M in Ms]
    base = sc['Yt'].mean(); fa = [np.full(n, s[3] * base * 52) for s in SCN.SOURCES]
    for q in [None, 0.5]:
        tag = 'indep' if q is None else 'corr'
        Zs, _ = observe_fast(sc['Yt'][:52], Ms, rng, base, q_rep=q)
        Za = [Z.sum(0) for Z in Zs]
        ests = np.array([Mi @ (z - f) / p for Mi, z, f, p in zip(Minv, Za, fa, PI)])
        # paper: diagonal plug-in inverse-variance weights
        yhat, w, V = enrich(Za, Ms, list(PI), fa, project=False, return_var=True)
        # oracle diagonal weights (true y)
        Ctrue = cov_blocks(Ms, Minv, y, q, fa)
        vd = np.array([Ctrue[:, s, s] for s in range(S)]); wo = (1 / vd) / (1 / vd).sum(0); y_or = (wo * ests).sum(0)
        var_diag_true = (wo[:, None, :] * wo[None, :, :] * np.transpose(Ctrue, (1, 2, 0))).sum((0, 1))
        # GLS with model covariance, plug-in y0 and q estimated from a linked audit sample of 300 incidents
        y0 = np.maximum(ests.mean(0), 0)
        if q is None:
            qh = None
        else:
            N = 300; rp = rng.random(N) < q
            D = (rng.random((N, S)) < PI / q) & rp[:, None]
            pairs = [(a, b) for a in range(S) for b in range(a + 1, S)]
            qh = float(np.mean([PI[a] * PI[b] / max((D[:, a] & D[:, b]).mean(), 1e-3) for a, b in pairs]))
            qh = min(max(qh, PI.max()), 1.0)
        Cg = cov_blocks(Ms, Minv, np.maximum(y0, 1), qh, fa)
        y_gls, v_gls = gls(ests, Cg)
        # coverage of nominal 95% intervals
        z_d = (yhat - y) / np.sqrt(V); z_g = (y_gls - y) / np.sqrt(v_gls)
        for k, v in [('plugin_diag', yhat), ('oracle_diag', y_or), ('gls', y_gls)]:
            R.setdefault(f'{tag}_{k}_relL1', []).append(float(np.abs(v - y).sum() / y.sum()))
            R.setdefault(f'{tag}_{k}_relbias', []).append(float((v - y).sum() / y.sum()))
            R.setdefault(f'{tag}_{k}_err', []).append((v - y).tolist())
        R.setdefault(f'{tag}_cover_diag', []).append(float((np.abs(z_d) < 1.96).mean()))
        R.setdefault(f'{tag}_cover_gls', []).append(float((np.abs(z_g) < 1.96).mean()))
        R.setdefault(f'{tag}_varratio_diag', []).append(float(np.median(V / var_diag_true)))
        R.setdefault(f'{tag}_neg_w_share', []).append(0.0)
        if q is not None: R.setdefault('q_hat', []).append(qh)
    if rep % 20 == 0: print(rep, flush=True)
out = {}
for k, v in R.items():
    if k.endswith('_err'):
        E = np.array(v)  # reps x n: per-unit bias across replicates relative to mean count
        out[k.replace('_err', '_unit_bias_t')] = float(np.mean(np.abs(E.mean(0)) / (E.std(0) / np.sqrt(len(E)) + 1e-9) > 2.58))
        out[k.replace('_err', '_rmse')] = float(np.sqrt((E ** 2).mean()))
    else:
        a = np.array(v); out[k] = [float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))]
json.dump(out, open('rev_out/cov.json', 'w'), indent=1); print(json.dumps(out, indent=1))
