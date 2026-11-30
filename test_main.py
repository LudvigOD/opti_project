import numpy as np

from non_linear_min import _BFGS, _DFP, _QN, non_linear_min

# from func_f import f
x = np.array([1.0, 2.0])
f = lambda x: np.sum(x**2)

print(non_linear_min(f, x, "DFP", 1e-10, False, True))
print(_QN(f, x, _DFP, 1e-10, False, False))
print(non_linear_min(f, x, "BFGS", 1e-10, False, True))
print(_QN(f, x, _BFGS, 1e-10, False, False))
