"""Ordered free-x poles with an exact shared G2 nose radius."""
import numpy as np
from scipy.interpolate import BSpline
from ..bspline_helper import create_knot_vector
from ._geometry import inverse

class CompactG2:

    def __init__(self, data, n):
        self.data = tuple((np.asarray(s) for s in data))
        self.n = n
        self.m = n - 3
        self.knots = create_knot_vector(n, 4)
        self.basis = BSpline(self.knots, np.eye(n), 4)
        self.a = self.basis(0.0, nu=1)[1]
        self.b = self.basis(0.0, nu=2)[2]
        self.size = 1 + 4 * self.m
        self.cache = None

    def poles(self, z):
        radius = np.exp(z[0])
        curves = []
        for side, sign in enumerate((1, -1)):
            at = 1 + 2 * self.m * side
            logits = np.r_[z[at:at + self.m], 0.0]
            weights = np.exp(logits - np.max(logits.real))
            weights = weights / np.sum(weights)
            x = np.r_[0.0, 0.0, np.cumsum(weights)] * self.data[side][-1, 0]
            handle = sign * np.sqrt(self.b * x[2] * radius) / self.a
            y = np.r_[0.0, handle, 0.1 * z[at + self.m:at + 2 * self.m], self.data[side][-1, 1]]
            curves.append(np.column_stack((x, y)))
        return np.array(curves)

    def evaluate(self, z):
        if self.cache is not None and np.array_equal(z, self.cache[0]):
            return self.cache[1:]
        cp = self.poles(z)
        dcp = np.empty((2, self.n, 2, self.size))
        for j in range(self.size):
            q = z.astype(complex)
            q[j] += 1e-25j
            dcp[:, :, :, j] = self.poles(q).imag / 1e-25
        residuals = []
        jacobians = []
        for side, s in enumerate(self.data):
            curve = BSpline(self.knots, cp[side], 4)
            u = inverse(curve, s[:, 0])
            mat = self.basis(u)
            d = curve(u, nu=1)
            slope = np.divide(d[:, 1], d[:, 0], out=np.zeros(len(u)), where=d[:, 0] > 1e-15)
            jac = mat @ dcp[side, :, 1, :] - mat @ dcp[side, :, 0, :] * slope[:, None]
            residual = (curve(u)[:, 1] - s[:, 1]) / 0.0001
            residuals.append(residual)
            jacobians.append(jac / 0.0001)
        self.cache = (z.copy(), np.concatenate(residuals), np.vstack(jacobians))
        return self.cache[1:]
