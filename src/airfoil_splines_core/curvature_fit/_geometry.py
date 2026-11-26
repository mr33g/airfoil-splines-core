"""Geometry evaluation and independent bisection checks."""
import numpy as np

def geometric_values(d1, d2, d3):
    v2 = np.sum(d1 * d1, axis=-1)
    cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    cross_prime = d1[..., 0] * d3[..., 1] - d1[..., 1] * d3[..., 0]
    dot = np.sum(d1 * d2, axis=-1)
    curvature = cross / v2 ** 1.5
    curvature_s = cross_prime / v2 ** 2 - 3 * cross * dot / v2 ** 3
    return (curvature, curvature_s, np.sqrt(v2))

def inverse_bisection(curve, x):
    lo = np.zeros(len(x))
    hi = np.ones(len(x))
    for _ in range(48):
        mid = (lo + hi) / 2
        left = curve(mid)[:, 0] < x
        lo = np.where(left, mid, lo)
        hi = np.where(left, hi, mid)
    u = (lo + hi) / 2
    u[x == 0] = 0
    u[x == curve(1.0)[0]] = 1
    return u

def nose_check(curves):
    k = []
    ks = []
    for curve in curves:
        a, b, _ = geometric_values(*[curve(np.array([0.0]), nu=i) for i in (1, 2, 3)])
        k.append(float(a[0]))
        ks.append(float(b[0]))
    return dict(signed_curvature=k, arc_curvature_derivative=ks, relative_g2_mismatch=abs(abs(k[0]) - abs(k[1])) / max(abs(k[0]), abs(k[1])), relative_g3_mismatch=abs(ks[0] - ks[1]) / max(1, abs(ks[0]), abs(ks[1])))

def inverse(curve, x):
    x = np.asarray(x)
    start, end = curve(np.array([0.0, 1.0]))[:, 0]
    if end <= start or np.any(np.diff(curve.c[:, 0]) < -1e-14):
        return inverse_bisection(curve, x)
    u = np.sqrt(np.clip((x - start) / (end - start), 0, 1))
    lo = np.zeros(len(x))
    hi = np.ones(len(x))
    active = (x > start) & (x < end)
    for _ in range(20):
        ix = np.flatnonzero(active)
        if not len(ix):
            break
        uu = u[ix]
        f = curve(uu)[:, 0] - x[ix]
        d = curve(uu, nu=1)[:, 0]
        lo[ix] = np.where(f < 0, uu, lo[ix])
        hi[ix] = np.where(f >= 0, uu, hi[ix])
        step = np.divide(f, d, out=np.full_like(f, np.inf), where=d > 0)
        new = uu - step
        done = (f == 0) | np.isfinite(step) & (abs(step) <= 4 * np.finfo(float).eps)
        safe = np.isfinite(new) & (new > lo[ix]) & (new < hi[ix])
        new = np.where(safe | done, new, (lo[ix] + hi[ix]) / 2)
        u[ix] = np.clip(new, 0, 1)
        active[ix[done]] = False
    ix = np.flatnonzero(active)
    if len(ix):
        ll = lo[ix]
        hh = hi[ix]
        for _ in range(48):
            mid = (ll + hh) / 2
            left = curve(mid)[:, 0] < x[ix]
            ll = np.where(left, mid, ll)
            hh = np.where(left, hh, mid)
        u[ix] = (ll + hh) / 2
    u[x <= start] = 0.0
    u[x >= end] = 1.0
    return u
