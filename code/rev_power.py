"""Power benchmark (revision): 100 replicates, paired comparisons, dispersion-aware baselines."""
import numpy as np, json, sys, time
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
from scenario import make_scenario
from geo import *
from run_all import prepare, GH, F
from rev_lib import *
from sklearn.metrics import roc_auc_score
start, stride, total, npb = int(ARGV[0]), int(ARGV[1]), int(ARGV[2]), int(ARGV[3])
rows = []
for rep in range(start, total, stride):
    rng = np.random.default_rng(1000 + rep)
    sc = make_scenario(rng); d = prepare(sc, rng)
    yh, E, c, W, tr = d['yh'], d['E'], d['c'], sc['W'], sc['truth']; En = E * yh.sum() / E.sum()
    ye, Ee = eff(yh, E, c)
    zz, Zm = flex_zones(W, sc['pts'])
    M = {}
    M['geohot'] = geohot(yh, E, W, rng, disp=c, **GH)
    M['kulldorff'] = kulldorff_circular(yh, En, sc['pts'], rng)
    M['kulldorff_eff'] = kulldorff_circular(ye, Ee, sc['pts'], rng)
    M['kulldorff_nb'] = kulldorff_nb(yh, En, sc['pts'], rng)
    M['flex'] = zone_scan(yh, En, zz, Zm, rng)
    M['flex_eff'] = zone_scan(ye, Ee, zz, Zm, rng)
    M['uls'] = uls(yh, En, W, rng)
    M['uls_eff'] = uls(ye, Ee, W, rng)
    M['gi_fdr'] = gi_fdr(yh / En, W)
    M['lisa'] = lisa_hh(yh / En, W, rng)
    if rep < npb:
        mx, k_hat, _ = calibrate_and_bootstrap(d, sc, rng, B=99, **GH)
        h, s, _ = geohot_from_null(yh, E, W, c, mx, **GH); M['geohot_pb'] = (h, s)
    res = {'rep': rep}
    for k, (h, s) in M.items():
        res[k] = F(h, tr) + [float(roc_auc_score(tr, s))]
    rows.append(res)
    json.dump(rows, open(f'rev_out/power_{start}.json', 'w'))
    print('power', rep, round(res['geohot'][2], 3), round(res['uls_eff'][2], 3), flush=True)
