"""Include the reference tangent in data-derived trailing-edge bounds."""
from ._hessian import LocalHessianProblem

class ReferenceTangentProblem(LocalHessianProblem):

    def __init__(self, reference, data):
        super().__init__(reference, data)
        self.original_ranges = self.ranges.copy()
        self.ranges = [(min(lo, c(1, nu=1)[1] / c(1, nu=1)[0]), max(hi, c(1, nu=1)[1] / c(1, nu=1)[0])) for (lo, hi), c in zip(self.ranges, reference)]
