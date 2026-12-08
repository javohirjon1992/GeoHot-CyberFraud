import numpy as np
def multipletests(p, q, method='fdr_bh'):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    ok = p[o] <= q * np.arange(1, m + 1) / m
    k = np.max(np.flatnonzero(ok)) + 1 if ok.any() else 0
    rej = np.zeros(m, bool); rej[o[:k]] = True
    return rej, None
