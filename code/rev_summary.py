"""Summaries for the revised manuscript (Tables 5-7, S1) from rev_out/*.json."""
import json, glob, numpy as np
from rev_lib import cp_interval
ci = lambda a: 1.96 * np.std(a, ddof=1) / np.sqrt(len(a))
def load(pat):
    seen, out = set(), []
    for r in sum([json.load(open(f)) for f in sorted(glob.glob(pat))], []):
        if r['rep'] in seen: continue
        seen.add(r['rep']); out.append(r)
    return out
OUT = {}
# ---- Table 5: power (100 replicates)
pw = load('rev_out/power_*.json'); OUT['n_power'] = len(pw)
names = [('gi_fdr', '$G_i^*$ with FDR [@ord]'), ('lisa', 'LISA [@anselin]'), ('kulldorff', 'Circular scan [@kulldorff]'),
         ('kulldorff_eff', 'Circular scan, effective counts'), ('kulldorff_nb', 'Circular scan, quasi-Poisson/NB null [@zhang12]'),
         ('flex', 'FlexScan [@tango]'), ('flex_eff', 'FlexScan, effective counts'), ('uls', 'ULS scan [@patil]'),
         ('uls_eff', 'ULS scan, effective counts'), ('geohot', 'GeoHot, working null'), ('geohot_pb', 'GeoHot, full-pipeline bootstrap')]
rows = ['| Method | P | R | F1 | AUC |']
for k, lab in names:
    a = np.array([r[k] for r in pw])
    rows.append(f'| {lab} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.3f} ± {ci(a[:,2]):.3f} | {a[:,3].mean():.3f} |')
OUT['table5'] = '\n'.join(rows)
same = np.mean([abs(r['geohot'][2] - r['geohot_pb'][2]) < 1e-12 for r in pw]); OUT['pb_same_share'] = float(same)
# ---- Table 6: common bootstrap
pn = load('rev_out/pbm_null_*.json'); pp = load('rev_out/pbm_power_*.json')
rows = ['| Search (same full-pipeline bootstrap) | P | R | F1 | AUC | FWER (95% CI) |']
for k, lab in [('circ_pb', 'Circular scan'), ('flex_pb', 'FlexScan'), ('uls_pb', 'ULS scan'), ('geohot_pb', 'GeoHot')]:
    a = np.array([r[k] for r in pp]); x = int(sum(r[k] for r in pn)); lo, hi = cp_interval(x, len(pn))
    rows.append(f'| {lab} | {a[:,0].mean():.3f} | {a[:,1].mean():.3f} | {a[:,2].mean():.3f} ± {ci(a[:,2]):.3f} | {a[:,3].mean():.3f} | {x}/{len(pn)} = {x/len(pn):.3f} ({lo:.3f}–{hi:.3f}) |')
    OUT['pbm_' + k] = [float(a[:,0].mean()), float(a[:,1].mean()), float(a[:,2].mean()), x, len(pn)]
g = np.array([r['geohot_pb'] for r in pp])
for k in ['circ_pb', 'flex_pb', 'uls_pb']:
    a = np.array([r[k] for r in pp]); OUT['pbm_diff_' + k] = [float((g[:,0]-a[:,0]).mean()), float(ci(g[:,0]-a[:,0])), float((g[:,2]-a[:,2]).mean()), float(ci(g[:,2]-a[:,2]))]
OUT['table6'] = '\n'.join(rows); OUT['n_pbm'] = [len(pn), len(pp)]
# ---- Table 7: null scenarios
meth = [('gi_fdr', '$G_i^*$ with FDR'), ('kulldorff', 'Circular scan'), ('kulldorff_eff', 'Circular scan, effective counts'),
        ('kulldorff_nb', 'Circular scan, quasi-Poisson/NB'), ('flex_eff', 'FlexScan, effective counts'), ('uls_eff', 'ULS scan, effective counts'),
        ('geohot_noadm', 'GeoHot without admissibility rule'), ('geohot', 'GeoHot, working null'), ('geohot_pb', 'GeoHot, full-pipeline bootstrap')]
S = {s: load(f'rev_out/null_{s}_*.json') for s in ['N0', 'N1', 'N2', 'N3']}
S = {s: v for s, v in S.items() if v}
rows = ['| Method | ' + ' | '.join(S) + ' |']; OUT['null'] = {}; NN = {}
for k, lab in meth:
    cells = []
    for s, rr in S.items():
        v = [r[k] for r in rr if k in r]
        if not v: cells.append('–'); continue
        x = int(sum(v)); lo, hi = cp_interval(x, len(v)); NN.setdefault(k, {})[s] = len(v)
        cells.append(f'{x/len(v):.3f} ({lo:.3f}–{hi:.3f})'); OUT['null'][f'{s}|{k}'] = [x, len(v), lo, hi]
    rows.append(f'| {lab} | ' + ' | '.join(cells) + ' |')
OUT['null_n'] = NN
OUT['table7'] = '\n'.join(rows)
OUT['phi'] = {s: float(np.median([r['phi'] for r in rr])) if rr else None for s, rr in S.items()}
json.dump(OUT, open('rev_out/summary.json', 'w'), indent=1)
print(OUT['table5']); print(OUT['table6']); print(OUT['table7']); print({k: v for k, v in OUT.items() if not k.startswith('table') and k != 'null'})
