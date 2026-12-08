import numpy as np, json, time, sys
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score
from scenario import *
from geo import *

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
PIS = [s[1] for s in SOURCES]
OUT = {}

def F(h, tr):
    tp = (h & tr).sum(); p = tp / max(h.sum(), 1); r = tp / tr.sum()
    return [p, r, 2 * p * r / max(p + r, 1e-9)]

def prepare(sc, rng, weeks=52):
    Ms, Zs, fs = observe(sc, rng)
    Za = [Z[:weeks].sum(0) for Z in Zs]; fa = [f * weeks for f in fs]
    yh, w, V = enrich(Za, Ms, PIS, fa, return_var=True)
    Zw = np.array([enrich([Z[t] for Z in Zs], Ms, PIS, fs, project=False)[0] for t in range(sc['T'])])
    phi = block_dispersion(Zw[:weeks])
    de = V / np.maximum(yh, 1); c = phi * de / np.median(de)
    X = np.column_stack([(sc['dig'] - sc['dig'].mean()) / sc['dig'].std(), sc['eld']])
    E, b = poisson_glm(yh, sc['P'], X)
    return dict(Ms=Ms, Zs=Zs, fs=fs, Za=Za, fa=fa, yh=yh, w=w, V=V, Zw=Zw, phi=phi, c=c, E=E, b=b)

GH = dict(gamma=0.8, kappa=1.0)

def main():
    global SAVE, SAVE6

    # ============================================================ E1 + E2 + E5 asosiy takrorlashlar
    E1 = {k: [] for k in ['naive', 'single_raw', 'single', 'proposed_eq', 'proposed']}
    E1s = {k: [] for k in E1}
    E1det = {k: [] for k in ['naive', 'single', 'proposed']}
    E2 = {}; E2auc = {}; E2time = {}
    E5 = {}
    phis = []
    for rep in range(REPS):
        rng = np.random.default_rng(1000 + rep)
        sc = make_scenario(rng); d = prepare(sc, rng)
        ytrue = sc['Yt'][:52].sum(0).astype(float); tr = sc['truth']; W = sc['W']
        phis.append(d['phi'])
        # --- E1 boyitish
        naive = sum(d['Za']); s1raw = d['Za'][0] / PIS[0]
        s1 = np.maximum(np.linalg.inv(d['Ms'][0]) @ (d['Za'][0] - d['fa'][0]) / PIS[0], 0)
        eqw = np.maximum(np.mean([np.linalg.inv(M) @ (z - f) / p for M, z, f, p in zip(d['Ms'], d['Za'], d['fa'], PIS)], 0), 0)
        for k, v in [('naive', naive), ('single_raw', s1raw), ('single', s1), ('proposed_eq', eqw), ('proposed', d['yh'])]:
            E1[k].append(np.abs(v - ytrue).sum() / ytrue.sum())
            E1s[k].append(spearmanr(v / sc['P'], ytrue / sc['P'])[0])
        X = np.column_stack([(sc['dig'] - sc['dig'].mean()) / sc['dig'].std(), sc['eld']])
        for k, v in [('naive', naive), ('single', s1), ('proposed', d['yh'])]:
            Ev, _ = poisson_glm(v, sc['P'], X)
            h, _ = geohot(v, Ev, W, rng, disp=d['c'], **GH)
            E1det[k].append(F(h, tr))
        # --- E2 aniqlash
        yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum()
        k = tr.sum()
        meth = {}
        t = time.time(); r = yh / En; h = np.zeros(len(r), bool); h[np.argsort(-r)[:k]] = True; meth['rate'] = (h, r, time.time() - t)
        t = time.time(); kd = kde_rate(yh, En, sc['pts']); h = np.zeros(len(r), bool); h[np.argsort(-kd)[:k]] = True; meth['kde'] = (h, kd, time.time() - t)
        t = time.time(); gz = gi_star(r, W); meth['gistar'] = (gz > 1.96, gz, time.time() - t)
        t = time.time(); hh, Ii = lisa_hh(r, W, rng); meth['lisa'] = (hh, Ii, time.time() - t)
        t = time.time(); hk, sk = kulldorff_circular(yh, En, sc['pts'], rng); meth['kulldorff'] = (hk, sk, time.time() - t)
        t = time.time(); h0, s0 = geohot(yh, E, W, rng, **GH); meth['geohot_nodisp'] = (h0, s0, time.time() - t)
        t = time.time(); h1, s1_ = geohot(yh, E, W, rng, disp=d['c'], **GH); meth['geohot'] = (h1, s1_, time.time() - t)
        for m, (h, s, tt) in meth.items():
            E2.setdefault(m, []).append(F(h, tr)); E2auc.setdefault(m, []).append(roc_auc_score(tr, s)); E2time.setdefault(m, []).append(tt)
        # ablatsiya
        for nm, kw in [('abl_noadm', dict(gamma=0.0, kappa=1.0)), ('abl_noBH', dict(bh=False, **GH)),
                       ('abl_gamma09', dict(gamma=0.9, kappa=1.0)), ('abl_seeds10', dict(n_seeds=10, **GH))]:
            h, _ = geohot(yh, E, W, rng, disp=d['c'], **kw)
            E2.setdefault(nm, []).append(F(h, tr))
        # --- E5 indeks
        P = sc['P']; c = d['c']
        def ebr(yv):
            Ex = En * yv.sum() / En.sum(); t_, _, _ = eb_smooth(yv / c, Ex / c); return t_ * Ex / P
        th = ebr(yh); y26 = np.maximum(d['Zw'][26:52].sum(0), 0); th26 = ebr(y26)
        gz_t = np.clip(gi_star(th26, W), -3, 5)
        mk = np.array([mann_kendall(d['Zw'][26:52, i]) for i in range(len(yh))])
        vul = 0.5 * minmax(sc['dig']) + 0.5 * minmax(sc['eld'])
        Xi = np.column_stack([minmax(th), minmax(gz_t), minmax(mk), vul])
        we = entropy_weights(Xi)
        A = np.array([[1, 2, 3, 3], [1/2, 1, 2, 2], [1/3, 1/2, 1, 1], [1/3, 1/2, 1, 1]])
        wa, CR = ahp_weights(A)
        wc = 0.5 * we + 0.5 * wa
        target = sc['target'][52:60].sum(0) / P
        top = set(np.argsort(-target)[:20]); ez = set(sc['zones'][EMERGE_Z])
        variants = {'hki': Xi @ wc, 'entropy': Xi @ we, 'ahp': Xi @ wa, 'equal': Xi.mean(1),
                    'eb_only': th, 'raw_rate': yh / P, 'last26': th26}
        for kk, v in variants.items():
            o = set(np.argsort(-v)[:20])
            E5.setdefault(kk, []).append([spearmanr(v, target)[0], len(o & top) / 20, len(o & ez) / len(ez)])
        E5.setdefault('we', []).append(we.tolist()); E5.setdefault('CR', []).append(CR)
        if rep == 0:
            SAVE = dict(sc=sc, d=d, meth=meth, Xi=Xi, wc=wc, we=we, wa=wa, th=th, gz_t=gz_t, mk=mk, target=target, th26=th26)
        print('rep', rep, 'done', flush=True)

    agg = lambda D: {k: np.mean(v, 0).round(4).tolist() for k, v in D.items()}
    sd = lambda D: {k: np.std(v, 0).round(4).tolist() for k, v in D.items()}
    OUT['E1_relL1'] = agg(E1); OUT['E1_relL1_sd'] = sd(E1); OUT['E1_spearman'] = agg(E1s); OUT['E1_det'] = agg(E1det)
    OUT['phi_mean'] = float(np.mean(phis))
    OUT['E2_PRF'] = agg(E2); OUT['E2_PRF_sd'] = sd(E2); OUT['E2_auc'] = agg(E2auc); OUT['E2_time'] = agg(E2time)
    OUT['E5'] = {k: np.mean(v, 0).round(4).tolist() for k, v in E5.items() if k not in ('we', 'CR')}
    OUT['E5_sd'] = {k: np.std(v, 0).round(4).tolist() for k, v in E5.items() if k not in ('we', 'CR')}
    OUT['E5_we_mean'] = np.mean(E5['we'], 0).round(4).tolist(); OUT['E5_wa'] = SAVE['wa'].round(4).tolist(); OUT['E5_CR'] = float(E5['CR'][0])

    # ============================================================ E3 nol gipoteza kalibrlash
    E3 = {}
    for rep in range(REPS):
        rng = np.random.default_rng(5000 + rep)
        sc = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=0.0); d = prepare(sc, rng)
        yh, E = d['yh'], d['E']; En = E * yh.sum() / E.sum(); r = yh / En
        E3.setdefault('gistar', []).append(bool((gi_star(r, sc['W']) > 1.96).any()))
        E3.setdefault('lisa', []).append(bool(lisa_hh(r, sc['W'], rng)[0].any()))
        E3.setdefault('kulldorff', []).append(bool(kulldorff_circular(yh, En, sc['pts'], rng)[0].any()))
        E3.setdefault('geohot_nodisp', []).append(bool(geohot(yh, E, sc['W'], rng, **GH)[0].any()))
        E3.setdefault('geohot', []).append(bool(geohot(yh, E, sc['W'], rng, disp=d['c'], **GH)[0].any()))
    OUT['E3_fwer'] = {k: float(np.mean(v)) for k, v in E3.items()}

    # ============================================================ E6 dinamika
    E6 = {'a_s': [], 'a_n': [], 'rho': [], 'mono': [], 'beta': []}; FC = {}; DEL = {}; FA = {}
    for rep in range(REPS):
        rng = np.random.default_rng(9000 + rep)
        sc = make_scenario(rng); d = prepare(sc, rng)
        P = sc['P']; Wp = P[:, None] * sc['Wr'] / P[None, :]
        Yw = np.maximum(d['Zw'], 0)
        best = None
        for beta in [0.3, 0.5, 0.7]:
            g = geo_kernel(beta, LAGS)
            mu, a_s, a_n, ll = em_hawkes(Yw[:40], Wp, g)
            if best is None or ll[-1] > best[-1][-1]:
                best = (beta, g, mu, a_s, a_n, ll)
        beta, g, mu, a_s, a_n, ll = best
        E6['a_s'].append(a_s); E6['a_n'].append(a_n); E6['beta'].append(beta)
        E6['rho'].append(float(np.max(np.abs(np.linalg.eigvals(a_s * np.eye(len(P)) + a_n * Wp)))))
        E6['mono'].append(float(np.all(np.diff(ll) >= -1e-6)))
        S = lagged(Yw, g); N = S @ Wp.T
        ytrue = sc['Yt'].astype(float)
        preds = {'hawkes': mu[None, :] + a_s * S + a_n * N,
                 'naive': np.vstack([Yw[:1], Yw[:-1]]),
                 'ma4': np.array([Yw[max(0, t - 4):t].mean(0) if t > 0 else Yw[0] for t in range(len(Yw))]),
                 'ma8': np.array([Yw[max(0, t - 8):t].mean(0) if t > 0 else Yw[0] for t in range(len(Yw))]),
                 'mean': np.tile(Yw[:40].mean(0), (len(Yw), 1))}
        for k, pr in preds.items():
            e = pr[40:52] - ytrue[40:52]
            FC.setdefault(k, []).append([np.abs(e).mean(), np.sqrt((e ** 2).mean())])
        # paydo bo'layotgan o'choq: monitoring
        ez = sc['zones'][EMERGE_Z]; others = np.flatnonzero(~sc['truth']); n = len(P)
        Ws = sc['W'] + np.eye(n)
        for nm, Ys in [('unit', Yw), ('pool', Yw @ Ws.T)]:
            m0 = Ys[:20].mean(0); disp = np.median(Ys[:20].var(0, ddof=1) / np.maximum(m0, 1e-9))
            mm = {'shewhart': lambda x, i: ewma_alarm(x, 1.0, base=(m0[i], np.sqrt(disp * m0[i]))) > 3.5,
                  'ewma': lambda x, i: ewma_alarm(x, 0.3, base=(m0[i], np.sqrt(disp * m0[i]))) > 3.5,
                  'cusum': lambda x, i: poisson_cusum(x, m0[i], 2.0, 6, disp) > 6}
            for mn, f in mm.items():
                first = []; fa = []
                for i in list(ez) + list(others):
                    al = np.flatnonzero(f(Ys[20:52, i], i))
                    if i in ez:
                        post = al[al + 20 >= EMERGE_T]; first.append((post[0] + 20 - EMERGE_T) if len(post) else 22)
                    else:
                        fa.append(len(al) / 32)
                DEL.setdefault(nm + '_' + mn, []).append([min(first), float(np.median(first)), float(np.mean(fa))])
        if rep == 0:
            SAVE6 = dict(sc=sc, Yw=Yw, preds=preds, ll=ll, best=(beta, mu, a_s, a_n))
    OUT['E6'] = {k: [float(np.mean(v)), float(np.std(v))] for k, v in E6.items()}
    OUT['E6_fc'] = agg(FC); OUT['E6_mon'] = agg(DEL)

    # EM izchilligi: haqiqiy hisoblarda qator uzunligi bo'yicha
    REC = {}
    for rep in range(min(REPS, 10)):
        rng = np.random.default_rng(7000 + rep)
        sc = make_scenario(rng, T=200, zmult=[1, 1, 1, 1]); P = sc['P']
        Wp = P[:, None] * sc['Wr'] / P[None, :]
        for T in [52, 104, 200]:
            mu, a_s, a_n, ll = em_hawkes(sc['Yt'][:T].astype(float), Wp, geo_kernel(BETA, LAGS), iters=3000, tol=1e-10)
            REC.setdefault(T, []).append([a_s, a_n, float(np.all(np.diff(ll) >= -1e-6)), len(ll)])
    OUT['E6_rec'] = {str(k): np.mean(v, 0).round(4).tolist() for k, v in REC.items()}
    OUT['E6_rec_sd'] = {str(k): np.std(v, 0).round(4).tolist() for k, v in REC.items()}
    # hisoblash vaqti
    TM = {}
    for n in [200, 500, 1000, 2000]:
        rng = np.random.default_rng(n)
        sc = make_scenario(rng, n=n, T=30); y = sc['Yt'].sum(0).astype(float)
        E = sc['P'] * y.sum() / sc['P'].sum()
        t = time.time(); geohot(y, E, sc['W'], rng, R=99, **GH); t1 = time.time() - t
        t = time.time(); kulldorff_circular(y, E, sc['pts'], rng, R=99); t2 = time.time() - t
        t = time.time(); lisa_hh(y / E, sc['W'], rng, perms=499); t3 = time.time() - t
        TM[n] = [t1, t2, t3]
    OUT['time_scaling'] = {str(k): v for k, v in TM.items()}
    json.dump(OUT, open('results.json', 'w'), indent=1)
    import pickle
    pickle.dump(dict(SAVE=SAVE, SAVE6=SAVE6), open('save.pkl', 'wb'))
    print(json.dumps(OUT, indent=1))


if __name__ == '__main__':
    main()
