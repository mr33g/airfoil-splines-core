"""Exact local chain-rule Hessians for objective and constraints."""
import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
from ._derivatives import AnalyticProblem
from ._cache import ExactCache
from ._geometry import geometric_values

def outer(x, y):
    return x[:, :, None] * y[:, None, :]

def add(a, b):
    return tuple((x + y for x, y in zip(a, b)))

def neg(a):
    return tuple((-x for x in a))

def mul(a, b):
    av, ag, ah = a
    bv, bg, bh = b
    return (av * bv, ag * bv[:, None] + bg * av[:, None], ah * bv[:, None, None] + bh * av[:, None, None] + outer(ag, bg) + outer(bg, ag))

def power(a, p):
    v, g, h = a
    d = p * v ** (p - 1)
    dd = p * (p - 1) * v ** (p - 2)
    return (v ** p, d[:, None] * g, d[:, None, None] * h + dd[:, None, None] * outer(g, g))

class LocalHessianProblem(AnalyticProblem):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pole_second = ExactCache(self.pole_second, limit=2)
        self.constraint_seconds = ExactCache(self.constraint_seconds, limit=2)
        self.objective_seconds = {}

    def pole_second(self, z):
        cp, d = self.pole_jac(z)
        h = np.zeros((2, self.n, 2, self.size, self.size))
        m = self.model.m
        for side in (0, 1):
            at = 1 + 2 * m * side
            logits = np.r_[z[at:at + m], 0.0]
            w = np.exp(logits - max(logits))
            w /= sum(w)
            eye = np.eye(m + 1)[:, :m]
            aa = eye - w[None, :m]
            cov = np.diag(w[:m]) - np.outer(w[:m], w[:m])
            hw = w[:, None, None] * (aa[:, :, None] * aa[:, None, :] - cov[None, :, :])
            hx = np.cumsum(hw, axis=0) * self.data[side][-1, 0]
            h[side, 2:, 0, at:at + m, at:at + m] = hx
            x = cp[side, 2, 0]
            dx = d[side, 2, 0]
            hh = h[side, 2, 0]
            logg = 0.5 * dx / x
            logg = logg.copy()
            logg[0] += 0.5
            logh = 0.5 * (hh / x - np.outer(dx, dx) / x ** 2)
            h[side, 1, 1] = cp[side, 1, 1] * (logh + np.outer(logg, logg))
        return (cp, d, h)

    def indices(self, side):
        m = self.model.m
        at = 1 + 2 * m * side
        return np.r_[0, np.arange(at, at + 2 * m)]

    def expand(self, h, side):
        ix = self.indices(side)
        out = np.zeros((len(h), self.size, self.size))
        out[:, ix[:, None], ix[None, :]] = h
        return out

    def jets(self, z, side, x, orders):
        cp, dc, hc = self.pole_second(z)
        c = BSpline(self.model.knots, cp[side], 4)
        ix = self.indices(side)
        dlocal = np.take(dc[side], ix, axis=2)
        hlocal = np.take(np.take(hc[side], ix, axis=2), ix, axis=3)
        size = len(ix)
        u = self.inverse(c, x)
        top = max(orders) + 2
        bs = [self.model.basis(u, nu=i) for i in range(top + 1)]
        vals = [c(u, nu=i) for i in range(top + 1)]
        dx = bs[0] @ dlocal[:, 0, :]
        dxu = bs[1] @ dlocal[:, 0, :]
        hxx = (bs[0] @ hlocal[:, 0].reshape(self.n, -1)).reshape(-1, size, size)
        ux = -dx / vals[1][:, 0, None]
        hu = -(hxx + outer(dxu, ux) + outer(ux, dxu) + vals[2][:, 0, None, None] * outer(ux, ux)) / vals[1][:, 0, None, None]
        out = {}
        for order in orders:
            for axis in (0, 1):
                g = bs[order] @ dlocal[:, axis, :]
                gu = bs[order + 1] @ dlocal[:, axis, :]
                hh = (bs[order] @ hlocal[:, axis].reshape(self.n, -1)).reshape(-1, size, size)
                out[order, axis] = (vals[order][:, axis], g + vals[order + 1][:, axis, None] * ux, hh + outer(gu, ux) + outer(ux, gu) + vals[order + 2][:, axis, None, None] * outer(ux, ux) + vals[order + 1][:, axis, None, None] * hu)
        return out

    def constraint_seconds(self, z):
        residual = []
        thick = []
        for side, s in enumerate(self.data):
            keep = (s[:, 0] > 1e-12) & (s[:, 0] < 1 - 1e-12)
            residual.append(self.expand(self.jets(z, side, s[keep, 0], (0,))[0, 1][2], side) / 0.0001)
            thick.append(self.expand(self.jets(z, side, self.tx, (0,))[0, 1][2], side) * 100)
        _, _, hp = self.pole_second(z)
        guards = []
        for side, (lo, hi) in enumerate(self.ranges):
            dx = hp[side, -1, 0] - hp[side, -2, 0]
            dy = hp[side, -1, 1] - hp[side, -2, 1]
            guards.extend([100 * dx, 100 * (dy - lo * dx), 100 * (hi * dx - dy)])
        return dict(residual=np.concatenate(residual), guard=np.array(guards), thick=thick[0] - thick[1])

    def constraint_hessian(self, z, v, kind):
        return np.einsum('i,ijk->jk', v, self.constraint_seconds(z)[kind])

    def objective_hessian(self, order=32):
        if order in self.objective_seconds:
            return self.objective_seconds[order]
        breaks = np.sqrt([0, 0.0001, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 1.0])
        g, w = leggauss(order)
        t = np.concatenate([(a + b) / 2 + (b - a) * g / 2 for a, b in zip(breaks[:-1], breaks[1:])])
        x = t * t
        weights = np.concatenate([w * (b - a) / 2 for a, b in zip(breaks[:-1], breaks[1:])]) * 2 * t
        refs = []
        for c in self.reference:
            u = self.inverse(c, x)
            ds = [c(u, nu=i) for i in (1, 2, 3)]
            k = geometric_values(*ds)[0]
            refs.append((k, weights * np.sqrt(1 + (ds[0][:, 1] / ds[0][:, 0]) ** 2)))

        def calc(z):
            hh = np.zeros((self.size, self.size))
            for side, (kr, wq) in enumerate(refs):
                j = self.jets(z, side, x, (1, 2))
                cross = add(mul(j[1, 0], j[2, 1]), neg(mul(j[1, 1], j[2, 0])))
                speed2 = add(mul(j[1, 0], j[1, 0]), mul(j[1, 1], j[1, 1]))
                k, kg, kh = mul(cross, power(speed2, -1.5))
                ix = self.indices(side)
                hh[np.ix_(ix, ix)] += 2 * kg.T @ (wq[:, None] * kg) + 2 * np.einsum('i,ijk->jk', wq * (k - kr), kh)
            return (hh + hh.T) / 2
        cache = ExactCache(calc, limit=2)
        self.objective_seconds[order] = cache
        return cache
