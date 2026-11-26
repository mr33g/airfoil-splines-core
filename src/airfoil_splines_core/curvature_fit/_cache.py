"""Bounded exact-key caches owned by each fit."""
from collections import OrderedDict
import numpy as np
from ._problem import Problem

class ExactCache:

    def __init__(self, fun, limit=128):
        self.fun = fun
        self.limit = limit
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __call__(self, z):
        z = np.asarray(z)
        key = (z.dtype.str, z.shape, z.tobytes())
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self.misses += 1
        value = self.fun(z)
        self.entries[key] = value
        if len(self.entries) > self.limit:
            self.entries.popitem(last=False)
        return value

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, capacity=self.limit, entries=len(self.entries))

class CachedProblem(Problem):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.caches = {}
        for name in ('pole_jac', 'thickness', 'guards', 'guard_jac'):
            cache = ExactCache(getattr(self, name))
            self.caches[name] = cache
            setattr(self, name, cache)
        cache = ExactCache(self.model.evaluate)
        self.model.evaluate = cache
        self.caches['model.evaluate'] = cache

    def objective(self, order=32):
        cache = ExactCache(super().objective(order))
        self.caches['objective_' + str(order) + '_' + str(len(self.caches))] = cache
        return cache
