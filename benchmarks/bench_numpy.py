"""Vectorized stratified Taylor WLS with independent residual sweep."""

from time import perf_counter_ns

import numpy as np
import pandas as pd

d = pd.read_csv("nhanes.csv")
w, x, y = (d[name].to_numpy(dtype=float) for name in ["weight", "age10", "female"])
keys = d[["h", "psu"]].to_numpy()
psus = np.r_[0, np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1]
strata = np.r_[0, np.flatnonzero(np.diff(keys[psus, 0])) + 1]
sizes = np.diff(np.r_[strata, len(psus)])
f = np.repeat(sizes / (sizes - 1), sizes)
start = perf_counter_ns()
sw = w.sum()
wx = w * x
bread = np.linalg.inv([[sw, wx.sum()], [wx.sum(), wx @ x]])
a, b = bread @ np.array([w @ y, wx @ y])
u = w * (y - (a + b * x))
s = np.stack((np.add.reduceat(u, psus), np.add.reduceat(x * u, psus)))
s -= np.repeat(np.add.reduceat(s, strata, axis=1) / sizes, sizes, axis=1)
v = bread @ ((s * f) @ s.T) @ bread.T
ms = (perf_counter_ns() - start) * 1e-6
print(ms, a, b, *np.sqrt(v.diagonal()), v[0, 1], len(w))
