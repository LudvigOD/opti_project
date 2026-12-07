import numpy as np

from non_linear_min import non_linear_min
from rosenbrock import rosenbrock

TOL = 1e-7
RESTART = False
PRINT_OUT = True
METHOD = "BFGS"


print(f"{'Rosenbrock calc':-^30}")

print(f"{'Settings':-^5}")
print(f"   tol = {TOL}")
print(f"   restart = {RESTART}")
print(f"   print_out = {PRINT_OUT}")
print(f"   method = {METHOD}")

print()
print()

x0 = np.array([-3.0, 4.0])
print(f"x0 = {x0}")
# print(f"    {non_linear_min(rosenbrock, x0, METHOD, TOL, RESTART, PRINT_OUT)}")
non_linear_min(rosenbrock, x0, METHOD, TOL, RESTART, PRINT_OUT)
print()
