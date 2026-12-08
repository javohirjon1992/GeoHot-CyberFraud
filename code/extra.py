import numpy as np, json
from scenario import *
from geo import *
from run_all import prepare, F, PIS
OUT={}
# X1 boyitish sezgirligi
X1={}
for rep in range(15):
    rng=np.random.default_rng(3000+rep); sc=make_scenario(rng); Ms,Zs,fs=observe(sc,rng)
    yt=sc['Yt'][:52].sum(0).astype(float); Za=[Z[:52].sum(0) for Z in Zs]
    base=sc['Yt'].mean()
    def run(da=0,pm=1.0,fm=1.0):
        Mx=[geocode_matrix(sc['W'],min(max(a+da,0.55),0.99)) for (_,p,a,f) in SOURCES]
        px=[p*pm for (_,p,a,f) in SOURCES]
        fx=[np.full(len(yt),f*fm*base*52) for (_,p,a,f) in SOURCES]
        y,_=enrich(Za,Mx,px,fx); return np.abs(y-yt).sum()/yt.sum()
    for k,kw in [('asl',{}),('a-0.10',dict(da=-0.10)),('a-0.05',dict(da=-0.05)),('a+0.05',dict(da=0.05)),
                 ('pi*0.8',dict(pm=0.8)),('pi*1.2',dict(pm=1.2)),('phi*0.5',dict(fm=0.5)),('phi*2',dict(fm=2.0))]:
        X1.setdefault(k,[]).append(run(**kw))
OUT['X1']={k:[float(np.mean(v)),float(np.std(v))] for k,v in X1.items()}
print(OUT['X1'],flush=True)
# X2 o'choqlar bo'yicha to'liqlik
X2={}
for rep in range(15):
    rng=np.random.default_rng(1000+rep); sc=make_scenario(rng); d=prepare(sc,rng)
    yh,E=d['yh'],d['E']; En=E*yh.sum()/E.sum(); W=sc['W']
    hs={'gistar':gi_star(yh/En,W)>1.96,'kulldorff':kulldorff_circular(yh,En,sc['pts'],rng)[0],
        'geohot':geohot(yh,E,W,rng,disp=d['c'],gamma=0.8,kappa=1.0)[0]}
    for m,h in hs.items():
        for zi,z in enumerate(sc['zones']):
            X2.setdefault(m,{}).setdefault(zi,[]).append(h[z].mean())
OUT['X2']={m:{str(z):float(np.mean(v)) for z,v in d_.items()} for m,d_ in X2.items()}
print(OUT['X2'],flush=True)
# X3 parametr sezgirligi
X3={}
for rep in range(10):
    rng=np.random.default_rng(1000+rep); sc=make_scenario(rng); d=prepare(sc,rng)
    yh,E=d['yh'],d['E']; W=sc['W']; tr=sc['truth']
    for nm,kw in [('K=10',dict(Kmax=10)),('K=20',dict(Kmax=20)),('K=30',dict(Kmax=30)),
                  ('pmax=0.1',dict(pmax=0.1)),('pmax=0.3',dict(pmax=0.3)),
                  ('kappa=1.1',dict(kappa=1.1)),('kappa=1.2',dict(kappa=1.2)),('R=49',dict(R=49)),('R=199',dict(R=199))]:
        base=dict(gamma=0.8,kappa=1.0); base.update(kw)
        h,_=geohot(yh,E,W,rng,disp=d['c'],**base); X3.setdefault(nm,[]).append(F(h,tr))
OUT['X3']={k:np.mean(v,0).round(4).tolist() for k,v in X3.items()}
print(OUT['X3'],flush=True)
json.dump(OUT,open('extra.json','w'),indent=1)
