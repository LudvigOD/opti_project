import numpy as np

from line_search import golden_section_search_interval

x = np.array([1., 1.])
f = lambda x : np.sum(x**2)

a = 2
d = np.array([1.])**a
F = lambda lamb : f(x + lamb * d)

print(golden_section_search_interval(F, 0.000001, -1, 1))