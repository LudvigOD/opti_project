import numpy as np

from function_object import Function_object
from non_linear_min import _BFGS, _DFP, _QN, Penalty_Conf, non_linear_min
from rosenbrock import rosenbrock

# from func_f import f
x = np.array([1.0, 1.0])
f = lambda x: np.sum(x**2)
f_obj = Function_object(f)


print(f"{"Basic Tests":-^30}")
print(f"x0 = {x}")
print(non_linear_min(f, x, "DFP", 1e-6, False, False))
print(_QN(f_obj, x, _DFP, 1e-10, False, False))
print(non_linear_min(f, x, "BFGS", 1e-6, False, False))
print(_QN(f_obj, x, _BFGS, 1e-10, False, False))

print()
print()
print(f"{"Using penalties":-^30}")

def func(x: np.ndarray):
    exponent = np.prod(x)

    return np.e**exponent


def eq_cons1(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return np.sum(np.square(x)) - 10


def eq_cons2(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return x[1] * x[2] - 5 * x[3] * x[4]


def eq_cons3(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return x[0] ** 3 + x[2] ** 3 + 1


pen_conf = Penalty_Conf(eq_constraints=[eq_cons1, eq_cons2, eq_cons3])
# x0 = np.array([-2.0, 2.0, 2.0, -1.0, -1.0])
x0s = [np.array([-2.0, 2.0, 2.0, -1.0, -1.0]), np.array([1.0, -2.0, 3.0, -3.0, 3.0]), np.array([10.0, -20.0, 10.1, 30.3, 0.0])]

for x0 in x0s:
    print(f"x0 = {x0}")
    if all(x0 != x0s[2]): 
        print(f"    {non_linear_min(func, x0, "DFP", 1e-4, True, False, pen_conf)}")
    print(f"    {non_linear_min(func, x0, "BFGS", 1e-4, True, False, pen_conf)}")

print()
print()
print(f"{"Rosenbrock calc":-^30}")

x0s = [x, np.array([-3.0, -4.0]), np.array([-40.4, 50.2])]
for x0 in x0s:
    print(f"x0 = {x0}")
    print(f"    {non_linear_min(rosenbrock, x0, "DFP", 1e-10, True, False)}")
    print(f"    {non_linear_min(rosenbrock, x0, "BFGS", 1e-10, True, False)}")

