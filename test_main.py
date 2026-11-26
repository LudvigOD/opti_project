import numpy as np

from non_linear_min import _DFP, non_linear_min
x = np.array([-1.])
f = lambda x : np.sum(x**2)

a = 2
d = np.array([1.])**a
F = lambda lamb : f(x + lamb * d)

print(non_linear_min(f, x, "DFP", 0.01, False, True))
print(_DFP(f, x, 1e-8, False, False))