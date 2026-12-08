import numpy as np
from geo import *

SOURCES = [  # nomi, pi (aniqlash), acc (geokodlash aniqligi), phi (soxta xabarlar ulushi)
    ("Fuqarolar murojaatlari", 0.45, 0.92, 0.02),
    ("Ijtimoiy tarmoq signallari", 0.30, 0.70, 0.10),
    ("Bank va ochiq manbalar", 0.25, 0.85, 0.05),
]
ZSIZES = [6, 9, 5, 12]
ZMULT = [2.5, 2.0, 3.0, 1.8]
EMERGE_Z, EMERGE_T = 2, 30
A_SELF, A_NB, BETA, LAGS = 0.25, 0.25, 0.5, 8
U_SD = 0.15


def make_scenario(rng, n=200, T=60, r0=2e-5, territory=None, zmult=None, u_sd=None):
    zm = ZMULT if zmult is None else zmult
    usd = U_SD if u_sd is None else u_sd
    if territory is None:
        pts, polys, W = make_territory(n, rng)
    else:
        pts, polys, W = territory
    n = len(pts)
    P = np.exp(rng.normal(np.log(60000), 0.7, n))
    lp = (np.log(P) - np.log(P).mean()) / np.log(P).std()
    dig = np.clip(0.62 + 0.12 * lp + rng.normal(0, 0.06, n), 0.3, 0.97)
    eld = np.clip(0.11 - 0.02 * lp + rng.normal(0, 0.015, n), 0.04, 0.2)
    zd = (dig - dig.mean()) / dig.std()
    Wr = W / W.sum(1, keepdims=True)
    e = rng.normal(0, 1, n); u = e + Wr @ e; u = usd * (u - u.mean()) / u.std()
    theta = np.exp(0.35 * zd + u)
    # o'choqlar: bir-biridan uzoq urug'lar
    seeds = [int(rng.integers(n))]
    while len(seeds) < len(ZSIZES):
        d = np.min(np.linalg.norm(pts[:, None] - pts[seeds][None], axis=2), 1)
        seeds.append(int(np.argmax(d * (0.6 + 0.4 * rng.random(n)))))
    zones, used = [], set()
    for s, k in zip(seeds, ZSIZES):
        z = grow_zone(W, s, k, rng)
        zones.append(z)
    mult = np.ones((T, n))
    for zi, (z, m) in enumerate(zip(zones, zm)):
        t0 = EMERGE_T if zi == EMERGE_Z else 0
        mult[t0:, z] = m
    target = P[None, :] * r0 * theta[None, :] * mult
    A = A_SELF * np.eye(n) + A_NB * (P[:, None] * Wr / P[None, :])  # aholiga mutanosib tarqalish
    mu_t = np.maximum(target @ (np.eye(n) - A).T, 0.05 * target)
    g = geo_kernel(BETA, LAGS)
    BURN = 30  # o'tish davri: o'z-o'zini qo'zg'atish statsionar holatga chiqishi uchun
    mu_b = np.vstack([np.repeat(mu_t[:1], BURN, 0), mu_t])
    Yt = simulate_hawkes(mu_t[0], A, g, T + BURN, rng, mu_t=mu_b)[BURN:]
    truth = np.zeros(n, bool)
    for z in zones: truth[z] = True
    return dict(pts=pts, polys=polys, W=W, Wr=Wr, P=P, dig=dig, eld=eld, theta=theta, zones=zones,
                truth=truth, target=target, Yt=Yt, A=A, g=g, mu_t=mu_t, T=T)


def observe(sc, rng):
    """Uch manba bo'yicha haftalik kuzatuvlar: aniqlash, geokodlash xatosi, soxta xabarlar."""
    Yt, W = sc["Yt"], sc["W"]
    T, n = Yt.shape
    Ms, Zs, fs = [], [], []
    base = Yt.mean()
    for name, pi, acc, phi in SOURCES:
        M = geocode_matrix(W, acc)
        Z = np.zeros((T, n))
        for t in range(T):
            det = rng.binomial(Yt[t].astype(int), pi)
            for i in np.flatnonzero(det):
                Z[t] += rng.multinomial(det[i], M[:, i])
            Z[t] += rng.poisson(phi * base, n)
        Ms.append(M); Zs.append(Z); fs.append(np.full(n, phi * base))
    return Ms, Zs, fs
