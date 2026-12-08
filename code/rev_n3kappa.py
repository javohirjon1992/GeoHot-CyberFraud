import numpy as np, json, sys
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scenario import make_scenario
from geo import *
from run_all import prepare
out = {'k1.1': [], 'k1.2': [], 'maxrr': []}
for rep in range(60):
    rng = np.random.default_rng(8000 + rep)
    sc = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=0.15); d = prepare(sc, rng)
    th = sc['theta'] / np.average(sc['theta'], weights=sc['P']); out['maxrr'].append(float(np.quantile(th, 0.95)))
    for k in [1.1, 1.2]:
        out[f'k{k}'].append(bool(geohot(d['yh'], d['E'], sc['W'], rng, disp=d['c'], gamma=0.8, kappa=k)[0].any()))
print({k: float(np.mean(v)) for k, v in out.items()})
json.dump(out, open('rev_out/n3kappa.json', 'w'))
