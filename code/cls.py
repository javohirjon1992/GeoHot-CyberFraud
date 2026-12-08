import numpy as np, json
from scenario import *
from geo import *
from run_all import prepare
TYPES=['yangi','kuchayuvchi','barqaror','susayuvchi','uzilishli','fon']
def classify(Zw, E, W, P, c=None, rng=None, zthr=1.645, mkthr=1.96):
    n=Zw.shape[1]; H=np.zeros((4,n),bool)
    for q in range(4):
        yq=np.maximum(Zw[13*q:13*(q+1)].sum(0),0); Eq=E*yq.sum()/E.sum()
        H[q]=geohot(yq,Eq,W,rng,R=49,gamma=0.8,kappa=1.0,disp=c)[0]
    mk=np.array([mann_kendall(Zw[:52,i]) for i in range(n)])
    out=[]
    for i in range(n):
        h=H[:,i]; k=h.sum()
        if k==0: t='fon'
        elif h[3] and not h[:3].any(): t='yangi'
        elif h[3] and mk[i]>=mkthr: t='kuchayuvchi'
        elif (not h[3]) and mk[i]<=-mkthr: t='susayuvchi'
        elif k>=3 or (k==2 and h[3] and h[2]): t='barqaror'
        else: t='uzilishli'
        out.append(t)
    return np.array(out), H, mk
res={'em':[], 'pers':[], 'non':[]}; conf={}
for rep in range(30):
    rng=np.random.default_rng(1000+rep); sc=make_scenario(rng); d=prepare(sc,rng)
    c,H,mk=classify(d['Zw'],d['E'],sc['W'],sc['P'],c=None,rng=rng)
    ez=sc['zones'][EMERGE_Z]; pers=[i for k,z in enumerate(sc['zones']) if k!=EMERGE_Z for i in z]; non=np.flatnonzero(~sc['truth'])
    for nm,idx in [('em',ez),('pers',pers),('non',non)]:
        conf.setdefault(nm,{t:0 for t in TYPES})
        for t in c[idx]: conf[nm][t]+=1
tot={k:sum(v.values()) for k,v in conf.items()}
print(json.dumps({k:{t:round(v[t]/tot[k],3) for t in TYPES} for k,v in conf.items()},indent=1))
json.dump({k:{t:round(v[t]/tot[k],4) for t in TYPES} for k,v in conf.items()},open('cls.json','w'))
