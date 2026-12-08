"""Null calibration (revision): FWER with Clopper-Pearson intervals for GeoHot (working null),
GeoHot with full-pipeline parametric bootstrap, and dispersion-aware scan baselines."""
import numpy as np, json, sys, time
ARGV = sys.argv[1:]; sys.argv = sys.argv[:1]
import scenario as SCN
from scenario import make_scenario
from geo import *
from run_all import prepare, GH
from rev_lib import *

scen, start, stride, total, npb, nheavy = ARGV[0], int(ARGV[1]), int(ARGV[2]), int(ARGV[3]), int(ARGV[4]), int(ARGV[5])
FIRST = int(ARGV[6]) if len(ARGV) > 6 else 0
SEED = {'N0': 5000, 'N1': 6000, 'N2': 7000, 'N3': 8000}[scen]
if scen == 'N1':
    SCN.A_SELF, SCN.A_NB = 0.40, 0.35

def prepare_corr(sc, rng, q=0.5):
    Ms = [geocode_matrix(sc['W'], s[2]) for s in SCN.SOURCES]
    base = sc['Yt'].mean()
    Zs, fs = observe_fast(sc['Yt'], Ms, rng, base, q_rep=q, weeks=52)
    X = np.column_stack([(sc['dig'] - sc['dig'].mean()) / sc['dig'].std(), sc['eld']])
    r = Pipeline(Ms, X, sc['P']).run(Zs, fs)
    r.update(Ms=Ms, Zs=Zs, fs=fs); return r

rows = []
for rep in range(FIRST + start, total, stride):
    rng = np.random.default_rng(SEED + rep)
    sc = make_scenario(rng, zmult=[1, 1, 1, 1], u_sd=(0.15 if scen == 'N3' else 0.0))
    d = prepare_corr(sc, rng) if scen == 'N2' else prepare(sc, rng)
    yh, E, c, W = d['yh'], d['E'], d['c'], sc['W']; En = E * yh.sum() / E.sum()
    res = dict(rep=rep, phi=d['phi'])
    t = time.time(); res['geohot'] = bool(geohot(yh, E, W, rng, disp=c, **GH)[0].any()); res['t_geohot'] = time.time() - t
    if scen == 'N0': res['geohot_noadm'] = bool(geohot(yh, E, W, rng, disp=c, gamma=0.0, kappa=1.0)[0].any())
    res['kulldorff'] = bool(kulldorff_circular(yh, En, sc['pts'], rng)[0].any())
    ye, Ee = eff(yh, E, c)
    res['kulldorff_eff'] = bool(kulldorff_circular(ye, Ee, sc['pts'], rng)[0].any())
    res['kulldorff_nb'] = bool(kulldorff_nb(yh, En, sc['pts'], rng)[0].any())
    res['gi_fdr'] = bool(gi_fdr(yh / En, W)[0].any())
    res['gi_fdr_eff'] = bool(gi_fdr(ye / Ee, W)[0].any())
    if rep < nheavy:
        res['uls_eff'] = bool(uls(ye, Ee, W, rng)[0].any())
        zz, Zm = flex_zones(W, sc['pts'])
        res['flex_eff'] = bool(zone_scan(ye, Ee, zz, Zm, rng)[0].any())
    if rep < npb:
        t = time.time()
        mx, k_hat, _ = calibrate_and_bootstrap(d, sc, rng, B=99, **GH)
        h, _, T0 = geohot_from_null(yh, E, W, c, mx, **GH)
        res['geohot_pb'] = bool(h.any()); res['k_hat'] = k_hat; res['t_pb'] = time.time() - t
        res['pb_p'] = float((1 + (mx >= T0).sum()) / 100)
    rows.append(res)
    json.dump(rows, open(f'rev_out/null_{scen}_{FIRST}_{start}.json', 'w'))
    print(scen, rep, {k: v for k, v in res.items() if isinstance(v, bool) and v}, flush=True)
json.dump(rows, open(f'rev_out/null_{scen}_{FIRST}_{start}.json', 'w'))
