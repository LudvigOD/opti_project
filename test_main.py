import numpy as np

from function_object import Function_object
from non_linear_min import Penalty_Conf, non_linear_min
from rosenbrock import rosenbrock

# ---- settings ----
PRINT_OUT = False
TOL = 1e-6

# from func_f import f
x = np.array([1.0, 2.0])
f = lambda x: np.sum(x**2)
f_obj = Function_object(f)


print(f"{'Settings':-^30}")
print(f"   PRINT_OUT={PRINT_OUT}")
print(f"   TOL={TOL}")

print(f"{'Syntax':-^30}")
print("| x_min | f_min | total_func_evals | iter_count | gradient_norm |")

print(f"{'Basic Tests':-^30}")
print("####### f = x1^2 + x2^2 #######")
print(f"x0 = {x}")
print("---DFP---")
print(non_linear_min(f, x, "DFP", TOL, False, PRINT_OUT))
print("---BFGS---")
print(non_linear_min(f, x, "BFGS", TOL, False, PRINT_OUT))

print()
print()
print()


def func(x: np.ndarray) -> np.float64:
    exponent = np.prod(x)

    return np.e**exponent


def random_npoint_gen(n: int, min: float, max: float, seed: int = 42):
    np.random.seed = seed
    return np.random.uniform(low=min, high=max, size=(n))


def make_rand_quadratic_func(n: int):
    rng = np.random.default_rng(42)
    H = rng.standard_normal((n, n))  # Normal dist of numbers N(0,1)
    H = H @ H.T  # Now it is semipos. def.
    H = H + np.eye(n)  # Now its pos. def.

    c = rng.standard_normal((n, 1))

    def f(x: np.ndarray):
        assert x.shape == (n,) or x.shape[1] == 1, (
            f"Shape of x in quadritx function is bad: {c.shape}. It needs to be Nx1"
        )
        return (x.T @ H @ x + c.T @ x).item()

    return f, H, c


def eq_cons1(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return np.sum(np.square(x)) - 10


def eq_cons2(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return x[1] * x[2] - 5 * x[3] * x[4]


def eq_cons3(x: np.ndarray):
    assert len(x) == 5, "Bad x, len has to equal 5"
    return x[0] ** 3 + x[2] ** 3 + 1


pen_conf = Penalty_Conf(eq_constraints=[eq_cons1, eq_cons2, eq_cons3], pen_tol=1e-6)
x0s = [
    np.array([-2.0, 2.0, 2.0, -1.0, -1.0]),
    np.array([1.0, -2.0, 3.0, -3.0, 3.0]),
    np.array([10.0, -20.0, 10.1, 30.3, 0.0]),
]


print(f"{'Using penalties':-^30}")
print("####### f = exp(x1*x2*x3*x4*x5) /w beloning eq_constraints #######")
for x0 in x0s:
    print(f"{f'x0 = {x0}':-^5}")
    print("---DFP---")
    print(f"    {non_linear_min(func, x0, 'DFP', TOL, True, PRINT_OUT, pen_conf)}")
    print("---BFGS---")
    print(f"    {non_linear_min(func, x0, 'BFGS', TOL, True, PRINT_OUT, pen_conf)}")
    print()

print()
print()
print()


for restart in [True, False]:
    print(f"{f'Rosenbrock calc (Restart={restart})':-^30}")

    x0s = [x, np.array([-3.0, -4.0]), np.array([-40.4, 50.2]), np.array([1.0, 1.0])]
    for x0 in x0s:
        print(f"x0 = {x0}")
        print("---DFP---")
        print(f"    {non_linear_min(rosenbrock, x0, 'DFP', TOL, restart, PRINT_OUT)}")
        print("---BFGS---")
        print(f"    {non_linear_min(rosenbrock, x0, 'BFGS', TOL, restart, PRINT_OUT)}")
        print()


# Testing quadratic functoions
restart = True
are_sames = []
print(f"{'Testing quadratic function (BFGS)':-^30}")
for i in range(10, 71, 20):
    x0 = random_npoint_gen(i, -30, 30)
    print(f"Degree = {i}")
    f, H, c = make_rand_quadratic_func(i)
    print(f"------- H = {H}, c = {c} ------")
    print(f"---- x0 = {x0} ----")
    BFGS = non_linear_min(f, x0, "BFGS", TOL, restart, PRINT_OUT, max_iter=500)
    BFGS_min = BFGS[0]
    BFGS_fevals = BFGS[2]
    BFGS_iter = BFGS[3]
    print(f"    BFGS_minimizer: {BFGS_min}")
    min = np.linalg.solve(2 * H, -c)
    print(f"    real_minimizer: {min}")
    print()
    are_sames.append(np.all(np.abs(BFGS_min.ravel() - min.ravel()) <= TOL))
    print(
        f"    Minimizers are approx. the same (|BFGS_min - real_min| < {TOL})?: {are_sames[-1]}"
        # Needs ravel to ensure they are shape = (n,)
    )
    print(
        f"    BFGS: Total function evals: {BFGS_fevals}"
        # Needs ravel to ensure they are shape = (n,)
    )
    print(
        f"    Total amount of iterations: {BFGS_iter}"
        # Needs ravel to ensure they are shape = (n,)
    )

    print()
    print()

print(
    f"Out of {len(are_sames)} quadratic functions {sum(are_sames)} are correct with tol={TOL}"
)
