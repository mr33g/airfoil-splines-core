"""Reference-curvature objective and geometric constraints."""
import numpy as np
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
from ._model import CompactG2
from ._geometry import inverse, nose_check, geometric_values

class Problem:

    def __init__(self, reference, data):
        self.inverse = inverse
        self.reference = reference
        self.data = data
        self.n = len(reference[0].c)
        self.model = CompactG2(data, self.n)
        self.size = self.model.size
        assert all((np.array_equal(c.t, self.model.knots) for c in reference))
        self.z0 = np.zeros(self.size)
        self.z0[0] = np.log(1 / abs(nose_check(reference)['signed_curvature'][0]))
        m = self.model.m
        for side, c in enumerate(reference):
            at = 1 + 2 * m * side
            di = np.diff(c.c[1:, 0]) / c.c[-1, 0]
            if min(di) <= 0:
                raise ValueError('Reference has unordered x poles; outside experimental domain')
            self.z0[at:at + m] = np.log(di[:-1] / di[-1])
            self.z0[at + m:at + 2 * m] = c.c[2:-1, 1] / 0.1
        self.ranges = []
        for s in data:
            q = s[s[:, 0] >= 0.9]
            slopes = np.diff(q[:, 1]) / np.diff(q[:, 0])
            self.ranges.append((min(slopes), max(slopes)))
        self.tx = np.linspace(0, 1, 103)[1:-1]
        self.keep = np.concatenate([(s[:, 0] > 1e-12) & (s[:, 0] < 1 - 1e-12) for s in data])

    def curves(self, z):
        return tuple((BSpline(self.model.knots, p, 4) for p in self.model.poles(z)))

    def pole_jac(self, z):
        p = self.model.poles(z)
        d = np.empty((2, self.n, 2, self.size))
        for j in range(self.size):
            q = z.astype(complex)
            q[j] += 1e-25j
            d[:, :, :, j] = self.model.poles(q).imag / 1e-25
        return (p, d)

    def guards(self, z):
        out = []
        for p, (lo, hi) in zip(self.model.poles(z), self.ranges):
            dx = p[-1, 0] - p[-2, 0]
            dy = p[-1, 1] - p[-2, 1]
            out.extend([100 * (dx - 1e-05), 100 * (dy - lo * dx), 100 * (hi * dx - dy)])
        return np.array(out)

    def guard_jac(self, z):
        d = np.empty((6, self.size))
        for j in range(self.size):
            q = z.astype(complex)
            q[j] += 1e-25j
            d[:, j] = self.guards(q).imag / 1e-25
        return d

    def thickness(self, z):
        cp, dc = self.pole_jac(z)
        vals = []
        for p, d in zip(cp, dc):
            c = BSpline(self.model.knots, p, 4)
            u = self.inverse(c, self.tx)
            b = self.model.basis(u)
            der = c(u, nu=1)
            vals.append((c(u)[:, 1], b @ d[:, 1, :] - (der[:, 1] / der[:, 0])[:, None] * (b @ d[:, 0, :])))
        return ((vals[0][0] - vals[1][0]) * 100, (vals[0][1] - vals[1][1]) * 100)

    def objective(self, order=32):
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
        cache = []

        def calc(z):
            if cache and np.array_equal(z, cache[0]):
                return cache[1:]
            cp, dc = self.pole_jac(z)
            energy = 0.0
            gradient = np.zeros(self.size)
            gn = np.zeros((self.size, self.size))
            for side, (kr, wq) in enumerate(refs):
                c = BSpline(self.model.knots, cp[side], 4)
                d = dc[side]
                u = self.inverse(c, x)
                b = self.model.basis(u)
                b1 = self.model.basis(u, nu=1)
                b2 = self.model.basis(u, nu=2)
                d1, d2, d3 = [c(u, nu=i) for i in (1, 2, 3)]
                k, ks, speed = geometric_values(d1, d2, d3)
                du = -(b @ d[:, 0, :]) / d1[:, 0, None]
                jx1 = b1 @ d[:, 0, :]
                jy1 = b1 @ d[:, 1, :]
                jx2 = b2 @ d[:, 0, :]
                jy2 = b2 @ d[:, 1, :]
                cross = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
                dcross = jx1 * d2[:, 1, None] + d1[:, 0, None] * jy2 - jy1 * d2[:, 0, None] - d1[:, 1, None] * jx2
                jk = dcross / speed[:, None] ** 3 - 3 * cross[:, None] * (d1[:, 0, None] * jx1 + d1[:, 1, None] * jy1) / speed[:, None] ** 5 + (ks * speed)[:, None] * du
                e = k - kr
                energy += sum(wq * e ** 2)
                gradient += 2 * (wq * e) @ jk
                gn += 2 * jk.T @ (wq[:, None] * jk)
            cache[:] = [z.copy(), float(energy), gradient, gn]
            return cache[1:]
        return calc
