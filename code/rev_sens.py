"""GeoHot sensitivity (one parameter at a time) and graph-size scaling; power and FWER with intervals."""
import numpy as np, json, sys, time
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scenario import make_scenario
from geo import *
from run_all import prepare, GH, F
from rev_lib import cp_interval
part = ARGV[0]
SET = [('base', {}), ('m=10', dict(n_seeds=10)), ('m=40', dict(n_seeds=40)), ('K=10', dict(Kmax=10)), ('K=30', dict(Kmax=30)),
       ('pmax=0.1', dict(pmax=0.1)), ('pmax=0.3', dict(pmax=0.3)), ('gamma=0.6', dict(gamma=0.6)), ('gamma=0.7', dict(gamma=0.7)),
       ('gamma=0.9', dict(gamma=0.9)), ('kappa=1.1', dict(kappa=1.1)), ('kappa=1.2', dict(kappa=1.2))]
out = {}
if part == 'params':
    NP, NN = int(ARGV[1]), int(ARGV[2])
    for rep in range(NP):
        rng = np.random.default_rng(1000 + rep); sc = make_scenario(rng); d = prepare(sc, rng)
        for nm, kw in SET:
            p = dict(GH); p.update(kw)
            h, _ = geohot(d['yh'], d['E'], sc['W'], rng, disp=d['c'], **p); out.setdefault(nm, {}).setdefault('prf', []).append(F(h, sc['truth']))
        print('p', rep, flush=True)
    for rep in range(NN):
        rng = np.random.default_rng(5000 + rep); sc = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=0.0); d = prepare(sc, rng)
        for nm, kw in SET:
            p = dict(GH); p.update(kw)
            h, _ = geohot(d['yh'], d['E'], sc['W'], rng, disp=d['c'], **p); out[nm].setdefault('null', []).append(bool(h.any()))
        print('n', rep, flush=True)
    res = {nm: {'prf': np.mean(v['prf'], 0).round(4).tolist(), 'prf_ci': (1.96 * np.std(v['prf'], 0, ddof=1) / np.sqrt(NP)).round(4).tolist(),
                'fwer': float(np.mean(v['null'])), 'fwer_ci': cp_interval(int(np.sum(v['null'])), NN)} for nm, v in out.items()}
else:
    n, NP, NN = int(ARGV[1]), int(ARGV[2]), int(ARGV[3])
    pr, nl, tm = [], [], []
    for rep in range(NP):
        rng = np.random.default_rng(20000 + n + rep); sc = make_scenario(rng, n=n); d = prepare(sc, rng)
        t = time.time(); h, _ = geohot(d['yh'], d['E'], sc['W'], rng, disp=d['c'], **GH); tm.append(time.time() - t)
        pr.append(F(h, sc['truth'])); print('s', n, rep, flush=True)
    for rep in range(NN):
        rng = np.random.default_rng(30000 + n + rep); sc = make_scenario(rng, n=n, zmult=[1, 1, 1, 1], u_sd=0.0); d = prepare(sc, rng)
        nl.append(bool(geohot(d['yh'], d['E'], sc['W'], rng, disp=d['c'], **GH)[0].any())); print('sn', n, rep, flush=True)
    res = {'n': n, 'prf': np.mean(pr, 0).round(4).tolist(), 'prf_ci': (1.96 * np.std(pr, 0, ddof=1) / np.sqrt(NP)).round(4).tolist(),
           'fwer': float(np.mean(nl)), 'fwer_ci': cp_interval(int(np.sum(nl)), NN), 'time_s': float(np.mean(tm))}
json.dump(res, open(f'rev_out/sens_{part}_{ARGV[1]}.json', 'w'), indent=1); print(json.dumps(res, indent=1))
