import numpy as np

from non_linear_min import _BFGS, _QN, _DFP, non_linear_min
# from func_f import f
x = np.array([1.,2.])
f = lambda x : np.sum(x**2)

print(non_linear_min(f, x, "DFP", 1e-10, False, True))
print(_QN(f, x, _DFP, 1e-10, False, False))
print(non_linear_min(f, x, "BFGS", 1e-10, False, True))
print(_QN(f, x, _BFGS, 1e-10, False, False))