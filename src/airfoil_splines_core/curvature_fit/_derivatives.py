"""Analytical pole and implicit correspondence derivatives."""
import numpy as np
from scipy.interpolate import BSpline
from ._cache import CachedProblem, ExactCache

class AnalyticProblem(CachedProblem):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.evaluate = ExactCache(self.evaluate)
        self.caches['model.evaluate'] = self.model.evaluate

    def pole_jac(self, z):
        cp = self.model.poles(z)
        d = np.zeros((2, self.n, 2, self.size))
        m = self.model.m
        for side in range(2):
            at = 1 + 2 * m * side
            logits = np.r_[z[at:at + m], 0.0]
            w = np.exp(logits - np.max(logits))
            w /= np.sum(w)
            dw = -w[:, None] * w[None, :m]
            dw[np.arange(m), np.arange(m)] += w[:m]
            dx = np.cumsum(dw, axis=0) * self.data[side][-1, 0]
            d[side, 2:, 0, at:at + m] = dx
            handle = cp[side, 1, 1]
            d[side, 1, 1, 0] = 0.5 * handle
            d[side, 1, 1, at:at + m] = 0.5 * handle * dx[0] / cp[side, 2, 0]
            d[side, 2:-1, 1, at + m:at + 2 * m] = np.eye(m) * 0.1
        return (cp, d)

    def guard_jac(self, z):
        cp, d = self.pole_jac(z)
        out = []
        for side, (lo, hi) in enumerate(self.ranges):
            dx = d[side, -1, 0] - d[side, -2, 0]
            dy = d[side, -1, 1] - d[side, -2, 1]
            out.extend([100 * dx, 100 * (dy - lo * dx), 100 * (hi * dx - dy)])
        return np.array(out)

    def evaluate(self, z):
        cp, dcp = self.pole_jac(z)
        residuals = []
        jacobians = []
        for side, s in enumerate(self.data):
            curve = BSpline(self.model.knots, cp[side], 4)
            u = self.inverse(curve, s[:, 0])
            mat = self.model.basis(u)
            d = curve(u, nu=1)
            slope = np.divide(d[:, 1], d[:, 0], out=np.zeros(len(u)), where=d[:, 0] > 1e-15)
            jac = mat @ dcp[side, :, 1, :] - mat @ dcp[side, :, 0, :] * slope[:, None]
            residual = (curve(u)[:, 1] - s[:, 1]) / 0.0001
            residuals.append(residual)
            jacobians.append(jac / 0.0001)
        return (np.concatenate(residuals), np.vstack(jacobians))
