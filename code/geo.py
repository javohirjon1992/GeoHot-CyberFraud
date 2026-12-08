"""Kiberfiribgarlik tahdidlarining hududiy o'choqlarini aniqlash: asosiy usullar kutubxonasi.
Dissertatsiyaning II-IV boblarida bayon etilgan usul va algoritmlar realizatsiyasi."""
import numpy as np
from scipy.spatial import Voronoi
from scipy.special import xlogy

# ------------------------------------------------------------------ hudud
def make_territory(n, rng, lloyd=6):
    pts = rng.random((n, 2))
    for _ in range(lloyd):
        vor = _bounded_vor(pts)
        new = []
        for i in range(n):
            reg = vor.regions[vor.point_region[i]]
            poly = vor.vertices[reg]
            new.append(_centroid(poly))
        pts = np.clip(np.array(new), 1e-3, 1 - 1e-3)
    vor = _bounded_vor(pts)
    polys = [vor.vertices[vor.regions[vor.point_region[i]]] for i in range(n)]
    W = np.zeros((n, n))
    for a, b in vor.ridge_points:
        if a < n and b < n:
            W[a, b] = W[b, a] = 1
    return pts, polys, W

def _bounded_vor(p):
    m = np.vstack([p, p * [-1, 1], p * [-1, 1] + [2, 0], p * [1, -1], p * [1, -1] + [0, 2]])
    return Voronoi(m)

def _centroid(poly):
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    c = x * y1 - x1 * y
    A = c.sum() / 2
    if abs(A) < 1e-12:
        return poly.mean(0)
    return np.array([((x + x1) * c).sum(), ((y + y1) * c).sum()]) / (6 * A)

def grow_zone(W, seed, size, rng):
    zone = [seed]
    while len(zone) < size:
        fr = list({j for i in zone for j in np.flatnonzero(W[i]) if j not in zone})
        zone.append(rng.choice(fr))
    return zone

# ------------------------------------------------------------------ 1-vazifa: boyitish
def geocode_matrix(W, acc):
    """M[j,i] = P(hisobot j hududga yozildi | haqiqiy hudud i); ustunlar yig'indisi 1."""
    deg = W.sum(0)
    M = W * ((1 - acc) / np.maximum(deg, 1))[None, :]
    M[np.diag_indices_from(M)] = np.where(deg > 0, acc, 1.0)  # isolated unit: reports stay in the unit
    return M

def enrich(Z, Ms, pis, fs, project=True, return_var=False):
    """Heterogen manbalarni birlashtirish (2.1-teorema): har bir manba bo'yicha siljimagan baho
    y_s = M_s^{-1}(z_s - f_s)/pi_s va teskari dispersiya vaznlari."""
    ests, Minvs = [], []
    for z, M, pi, f in zip(Z, Ms, pis, fs):
        Minv = np.linalg.inv(M)
        ests.append(Minv @ (z - f) / pi); Minvs.append(Minv)
    ests = np.array(ests)
    # dispersiyalar kuzatuvning o'zidan emas, dastlabki teng vaznli baho orqali hisoblangan
    # kutilgan qiymatdan olinadi (vaznlarning ma'lumotlarga bog'liqligidan kelib chiqadigan siljishni kamaytirish)
    y0 = np.maximum(ests.mean(0), 0)
    vars_ = []
    for M, Minv, pi, f in zip(Ms, Minvs, pis, fs):
        Ez = pi * (M @ y0) + f
        vars_.append((Minv ** 2) @ np.maximum(Ez, 1.0) / pi ** 2)
    vars_ = np.array(vars_)
    w = (1 / vars_) / (1 / vars_).sum(0)
    y = (w * ests).sum(0)
    Vc = 1 / (1 / vars_).sum(0)  # birlashtirilgan baho dispersiyasi
    if project:
        y = np.maximum(y, 0)
    if return_var:
        return y, w, Vc
    return y, w

# ------------------------------------------------------------------ 2-vazifa: ko'rsatkichlar
def poisson_glm(y, E0, X, iters=50):
    """log mu = log E0 + X b (IRLS)."""
    Xc = np.column_stack([np.ones(len(y)), X])
    b = np.zeros(Xc.shape[1]); b[0] = np.log(y.sum() / E0.sum())
    for _ in range(iters):
        mu = E0 * np.exp(Xc @ b)
        z = Xc @ b + (y - mu) / mu
        WX = Xc * mu[:, None]
        b_new = np.linalg.solve(Xc.T @ WX, WX.T @ z)
        if np.max(abs(b_new - b)) < 1e-9:
            b = b_new; break
        b = b_new
    return E0 * np.exp(Xc @ b), b

def eb_smooth(y, E):
    """Marshall (1991) momentlar usuli bilan Puasson-Gamma empirik Bayes baholash (2.2-teorema)."""
    r = y / E
    m = y.sum() / E.sum()
    v = (E * (r - m) ** 2).sum() / E.sum() - m / E.mean()
    v = max(v, 1e-6 * m * m)
    b = m / v; a = m * b
    w = E / (E + b)
    return (a + y) / (b + E), w, (a, b)

def gi_star(x, W):
    """Getis-Ord G_i^* z-ko'rsatkichi (2.2-lemma)."""
    n = len(x)
    Ws = W + np.eye(n)
    xbar = x.mean(); S = np.sqrt((x ** 2).mean() - xbar ** 2)
    Wi = Ws.sum(1); S1 = (Ws ** 2).sum(1)
    num = Ws @ x - xbar * Wi
    den = S * np.sqrt((n * S1 - Wi ** 2) / (n - 1))
    return num / den

def morans_I(x, W):
    z = x - x.mean()
    return len(x) / W.sum() * (z @ W @ z) / (z @ z)

def lisa_hh(x, W, rng, perms=499, alpha=0.05):
    n = len(x); Wr = W / W.sum(1, keepdims=True)
    z = (x - x.mean()) / x.std()
    Ii = z * (Wr @ z)
    cnt = np.zeros(n)
    for _ in range(perms):
        zp = z[rng.permutation(n)]
        # shartli permutatsiya taqribi
        cnt += (z * (Wr @ zp) >= Ii)
    p = (cnt + 1) / (perms + 1)
    return (p < alpha) & (z > 0) & (Wr @ z > 0), Ii

def concentration_index(y, P):
    """Lorenz egri chizig'iga asoslangan konsentratsiya (Gini) indeksi (2.1-tasdiq)."""
    r = y / P
    o = np.argsort(r)
    cp = np.concatenate([[0], np.cumsum(P[o]) / P.sum()])
    cy = np.concatenate([[0], np.cumsum(y[o]) / y.sum()])
    return 1 - np.sum((cp[1:] - cp[:-1]) * (cy[1:] + cy[:-1]))

def mann_kendall(series):
    s = 0; T = len(series)
    for i in range(T - 1):
        s += np.sign(series[i + 1:] - series[i]).sum()
    var = T * (T - 1) * (2 * T + 5) / 18
    z = (s - np.sign(s)) / np.sqrt(var) if s != 0 else 0.0
    return z

# ------------------------------------------------------------------ 3-vazifa: model va algoritm
def llr(yz, Ez, Y, Etot=None):
    """Puasson haqiqatga o'xshashlik nisbati logarifmi (3.1-lemma).
    Etot berilmasa, E yig'indisi Y ga normallangan deb hisoblanadi."""
    if Etot is None:
        Etot = Y
    yz = np.asarray(yz, float); Ez = np.asarray(Ez, float)
    yo = Y - yz; eo = np.maximum(Etot - Ez, 1e-12)
    out = xlogy(yz, yz / Ez) + xlogy(yo, yo / eo) - xlogy(Y, Y / Etot)
    return np.where(yz / Ez > yo / eo, out, 0.0)

def greedy_zones(y, E, W, seeds, Kmax, pmax, ab=None, gamma=0.9, kappa=1.25):
    """Bog'langan zonani ochko'z kengaytirish (GeoHot, 3.1-algoritm 3-qadami).
    Qo'shilayotgan hudud aposterior joizlik shartini qanoatlantirishi kerak:
    P(theta_j > s(Z) | y_j) >= gamma, bu yerda s(Z) - zonadan tashqaridagi daraja (3.3-lemma)."""
    from scipy.stats import gamma as G
    Y = y.sum(); Etot = E.sum(); n = len(y)
    a, b = ab
    nb = [np.flatnonzero(W[i]) for i in range(n)]
    zones = []
    for s in seeds:
        if G.sf(kappa * (Y - y[s]) / (Etot - E[s]), a + y[s], scale=1 / (b + E[s])) < gamma:
            zones.append((0.0, [s])); continue
        Z = [s]; inZ = np.zeros(n, bool); inZ[s] = True
        yz, ez = y[s], E[s]
        best = (float(llr(yz, ez, Y, Etot)), list(Z))
        while len(Z) < Kmax:
            fr = np.array(sorted({j for i in Z for j in nb[i] if not inZ[j]}))
            if len(fr) == 0: break
            out_rate = (Y - yz) / (Etot - ez)
            ok = ((ez + E[fr]) <= pmax * Etot) & (G.sf(kappa * out_rate, a + y[fr], scale=1 / (b + E[fr])) >= gamma)
            if not ok.any(): break
            fr = fr[ok]
            vals = llr(yz + y[fr], ez + E[fr], Y, Etot)
            k = int(np.argmax(vals)); j = fr[k]
            Z.append(j); inZ[j] = True; yz += y[j]; ez += E[j]
            if vals[k] > best[0]:
                best = (float(vals[k]), list(Z))
        zones.append(best)
    return zones

def geohot(y, E, W, rng, n_seeds=20, Kmax=20, pmax=0.2, R=99, q=0.05, gamma=0.9, kappa=1.25, disp=None, null='poisson', bh=True, return_all=False):
    """GeoHot: dispersiya tuzatish -> EB-silliqlash -> G_i^* skrining -> bog'langan skan -> Monte-Karlo -> BH."""
    E = E * y.sum() / E.sum()
    # samarali hisoblar: c_i - dizayn effekti (ortiqcha dispersiya koeffitsienti)
    c = np.ones(len(y)) if disp is None else np.maximum(np.broadcast_to(np.asarray(disp, float), y.shape), 1.0)
    phi = c
    y = y / c; E = E / c
    th, _, _ = eb_smooth(y, E)
    def run(yy):
        t, _, ab = eb_smooth(yy, E)
        z = gi_star(t, W)
        seeds = np.argsort(-z)[:n_seeds]
        return greedy_zones(yy, E, W, seeds, Kmax, pmax, ab, gamma, kappa), z
    zones, z = run(y)
    T0 = np.array([zz[0] for zz in zones])
    Y = int(round(y.sum()))
    maxnull = np.empty(R)
    for r in range(R):
        if null == 'poisson':
            yy = rng.multinomial(Y, E / E.sum()).astype(float) * (y.sum() / max(Y, 1))
        else:  # fazoviy tuzilmasiz geterogenlik: Gamma-Puasson (manfiy binomial) nol gipoteza
            _, _, (a0, b0) = eb_smooth(y, E)
            yy = rng.poisson(E * rng.gamma(a0, 1 / b0, len(y))).astype(float)
        zn, _ = run(yy)
        maxnull[r] = max(zz[0] for zz in zn)
    p = (1 + (maxnull[None, :] >= T0[:, None]).sum(1)) / (R + 1)
    # BH protsedurasi
    o = np.argsort(p); m = len(p)
    thr = q * np.arange(1, m + 1) / m if bh else np.full(m, q)
    passed = p[o] <= thr
    kmax = np.max(np.flatnonzero(passed)) + 1 if passed.any() else 0
    sel = o[:kmax]
    # kesishmaydigan zonalarni LLR kamayishi tartibida tanlash (ikkilamchi o'choqlar qoidasi)
    sel = sorted(sel, key=lambda k: -zones[k][0])
    hot = np.zeros(len(y), bool); chosen = []
    for k in sel:
        Zl = zones[k][1]
        if zones[k][0] <= 0 or hot[Zl].any():
            continue
        hot[Zl] = True; chosen.append(k)
    score = np.zeros(len(y))
    for k, (v, Zl) in enumerate(zones):
        score[Zl] = np.maximum(score[Zl], v * (p[k] <= q))
    score = score + 1e-3 * z  # tartiblash uchun
    if return_all:
        return hot, score, zones, p, th, phi
    return hot, score

def kulldorff_circular(y, E, pts, rng, pmax=0.2, R=99, alpha=0.05, kmax=30):
    E = E * y.sum() / E.sum(); Y = y.sum(); n = len(y)
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    order = np.argsort(D, 1)[:, :kmax]
    def scan(yy):
        cy = np.cumsum(yy[order], 1); ce = np.cumsum(E[order], 1)
        L = llr(cy, ce, yy.sum()); L[ce > pmax * E.sum()] = 0
        return L
    L = scan(y)
    mx = np.array([scan(rng.multinomial(int(round(Y)), E / E.sum()).astype(float)).max() for _ in range(R)])
    hot = np.zeros(n, bool); used = np.zeros(n, bool)
    flat = np.argsort(-L, axis=None)
    for idx in flat[:2000]:
        c, k = divmod(idx, kmax)
        if L[c, k] <= 0: break
        p = (1 + (mx >= L[c, k]).sum()) / (R + 1)
        if p > alpha: break
        mem = order[c, :k + 1]
        if used[mem].any(): continue
        hot[mem] = True; used[mem] = True
    return hot, L.max(1)

def kde_rate(y, E, pts, h=0.06):
    D2 = ((pts[:, None] - pts[None]) ** 2).sum(2)
    K = np.exp(-D2 / (2 * h * h))
    return (K @ y) / (K @ E)

# ------------------------------------------------------------------ 4-vazifa: indeks
def minmax(x):
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)

def entropy_weights(X):
    Xp = X + 1e-12
    P = Xp / Xp.sum(0)
    n = X.shape[0]
    Ej = -(P * np.log(P)).sum(0) / np.log(n)
    d = 1 - Ej
    return d / d.sum()

def ahp_weights(A):
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real); w /= w.sum()
    n = A.shape[0]
    CI = (vals[k].real - n) / (n - 1)
    RI = {3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32}[n]
    return w, CI / RI

# ------------------------------------------------------------------ 5-vazifa: dinamika
def geo_kernel(beta, L):
    s = np.arange(1, L + 1)
    g = (1 - beta) * beta ** (s - 1)
    return g / g.sum()

def lagged(Yt, g):
    """S[t,i] = sum_s g(s) y_i(t-s)."""
    T, n = Yt.shape; L = len(g)
    S = np.zeros((T, n))
    for s in range(1, L + 1):
        S[s:] += g[s - 1] * Yt[:-s]
    return S

def simulate_hawkes(mu, A, g, T, rng, mu_t=None):
    n = len(mu); Yt = np.zeros((T, n)); L = len(g)
    for t in range(T):
        lam = (mu if mu_t is None else mu_t[t]).copy()
        for s in range(1, min(L, t) + 1):
            lam += g[s - 1] * (A @ Yt[t - s])
        Yt[t] = rng.poisson(lam)
    return Yt

def em_hawkes(Yt, Wr, g, iters=200, tol=1e-8):
    """Tarmoq Hawkes modeli parametrlarini EM bilan baholash (4.2-teorema)."""
    T, n = Yt.shape
    S = lagged(Yt, g); N = S @ Wr.T
    mu = Yt.mean(0) * 0.5 + 1e-3; a_s, a_n = 0.2, 0.2
    ll_hist = []
    for it in range(iters):
        lam = mu[None, :] + a_s * S + a_n * N
        ll = (xlogy(Yt, lam) - lam).sum()
        ll_hist.append(ll)
        pb = mu[None, :] / lam; ps = a_s * S / lam; pn = a_n * N / lam
        mu = (pb * Yt).sum(0) / T + 1e-9
        a_s = (ps * Yt).sum() / S.sum()
        a_n = (pn * Yt).sum() / N.sum()
        if it > 2 and abs(ll_hist[-1] - ll_hist[-2]) < tol * abs(ll_hist[-1]):
            break
    return mu, a_s, a_n, np.array(ll_hist)

def ewma_alarm(x, lam=0.3, L=3.0, base=None):
    """EWMA statistikasi va signal (4.1-tasdiq)."""
    m0, s0 = base
    z = m0; out = []
    for t, v in enumerate(x, 1):
        z = lam * v + (1 - lam) * z
        sd = s0 * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
        out.append((z - m0) / sd)
    return np.array(out)


def block_dispersion(Yw, blocks=4):
    """Blokli dispersiya indeksi: haftalik qatorni bloklarga bo'lib, blok yig'indilari
    dispersiyasining o'rtachaga nisbati medianasi (o'z-o'zini qo'zg'atish natijasidagi ortiqcha dispersiya)."""
    T = (Yw.shape[0] // blocks) * blocks
    B = Yw[:T].reshape(blocks, T // blocks, -1).sum(1)
    m = B.mean(0); v = B.var(0, ddof=1)
    ok = m > 0
    return float(np.median(v[ok] / m[ok]))


def poisson_cusum(x, m0, kappa=2.0, h=5.0, phi=1.0):
    """Puasson CUSUM (4.3-tasdiq): S_t = max(0, S_{t-1} + (x_t ln k - (k-1) m0)/phi)."""
    S = 0.0; out = []
    for v in x:
        S = max(0.0, S + (v * np.log(kappa) - (kappa - 1) * m0) / phi)
        out.append(S)
    return np.array(out)
