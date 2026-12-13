import numpy as np

from non_linear_min import Penalty_Conf, non_linear_min

# Constant vector for the 5D hypersphere problem
C_VEC = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

TEST_CASES = {
    # --- Unconstrained ---
    # 5D Rosenbrock: f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2)
    # Non-convex with a narrow, curved parabolic valley; tests convergence speed and step-size control.
    "rosenbrock_5d": {
        "f": lambda x: float(
            np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
        ),
        "eq": None,
        "starts": [
            np.array([-1.2, 1.0, -1.2, 1.0, -1.2]),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([-2.0, 2.0, 2.0, -1.0, -1.0]),
        ],
        "minimizers": [np.ones(5)],
    },
    # 4D Powell Singular: f(x) = (x0 + 10x1)^2 + 5(x2 - x3)^2 + (x1 - 2x2)^4 + 10(x0 - x3)^4
    # Hessian is singular at the minimum [0, 0, 0, 0]; tests numerical stability of second-order/quasi-Newton solvers.
    "powell_4d": {
        "f": lambda x: float(
            (x[0] + 10.0 * x[1]) ** 2
            + 5.0 * (x[2] - x[3]) ** 2
            + (x[1] - 2.0 * x[2]) ** 4
            + 10.0 * (x[0] - x[3]) ** 4
        ),
        "eq": None,
        "starts": [
            np.array([3.0, -1.0, 0.0, 1.0]),
            np.array([1.0, 1.0, 1.0, 1.0]),
        ],
        "minimizers": [np.zeros(4)],
    },
    # 4D Styblinski-Tang: f(x) = 0.5 * sum(x_i^4 - 16x_i^2 + 5x_i)
    # Separable multimodal function with 2^4 = 16 local minima; tests basin-of-attraction sensitivity.
    "styblinski_tang_4d": {
        "f": lambda x: float(0.5 * np.sum(x**4 - 16.0 * x**2 + 5.0 * x)),
        "eq": None,
        "starts": [
            np.array([-2.0, -2.0, -2.0, -2.0]),
            np.array([-4.0, -1.0, -3.0, -2.0]),
        ],
        "minimizers": [np.full(4, -2.903534027771177)],
    },
    # --- Equality-Constrained (h(x) = 0) ---
    # 4D Weighted Quadratic on a Hyperplane: min 0.5 * sum((i+1)*x_i^2) s.t. sum(x_i) - 1 = 0
    # Strictly convex quadratic with one linear equality constraint; clean baseline for KKT/Lagrange multiplier solvers.
    "weighted_quad_4d": {
        "f": lambda x: float(0.5 * np.sum(np.arange(1, 5, dtype=float) * (x**2))),
        "eq": [lambda x: np.array([np.sum(x) - 1.0])],
        "starts": [
            np.array([0.25, 0.25, 0.25, 0.25]),
            np.array([1.0, 0.0, 0.0, 0.0]),
        ],
        "minimizers": [np.array([0.48, 0.24, 0.16, 0.12])],
    },
    # 5D Linear Objective on a Unit Hypersphere: min c^T x s.t. ||x||_2^2 - 1 = 0
    # Linear objective with a nonlinear spherical constraint; tests handling of curved feasible manifolds.
    "linear_hypersphere_5d": {
        "f": lambda x: float(np.dot(C_VEC, x)),
        "eq": [lambda x: np.array([np.dot(x, x) - 1.0])],
        "starts": [
            np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0, 0.0, -1.0]),
        ],
        "minimizers": [-C_VEC / np.linalg.norm(C_VEC)],
    },
    # 5D Hock-Schittkowski #48: min (x0 - 1)^2 + (x1 - x2)^2 + (x3 - x4)^2
    # Subject to 2 linear equality constraints: sum(x) - 5 = 0 and x2 - 2(x3 + x4) + 3 = 0.
    # Standard benchmark testing multi-constraint linear feasibility with a degenerate/rank-deficient objective.
    "hs48_5d": {
        "f": lambda x: float(
            (x[0] - 1.0) ** 2 + (x[1] - x[2]) ** 2 + (x[3] - x[4]) ** 2
        ),
        "eq": [
            lambda x: float(np.sum(x) - 5.0),
            lambda x: float(x[2] - 2.0 * (x[3] + x[4]) + 3.0),
        ],
        "starts": [
            np.array([3.0, 5.0, -3.0, 2.0, -2.0]),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        ],
        "minimizers": [np.ones(5)],
    },
    # 3D Hyperbolic Cylinder: min ||x||_2^2 s.t. x0*x1 - 1 = 0 and x2 - x0 - x1 = 0
    # Minimizes squared distance to the origin on the intersection of a hyperbolic cylinder and a plane;
    # has two symmetric global minima: [1, 1, 2] and [-1, -1, -2].
    "hyperbolic_cylinder_3d": {
        "f": lambda x: float(np.sum(x**2)),
        "eq": [
            lambda x: float(x[0] * x[1] - 1.0),
            lambda x: float(x[2] - x[0] - x[1]),
        ],
        "starts": [
            np.array([2.0, 0.5, 2.5]),
            np.array([-2.0, -0.5, -2.5]),
        ],
        "minimizers": [
            np.array([1.0, 1.0, 2.0]),
            np.array([-1.0, -1.0, -2.0]),
        ],
    },
}


def check_minimizer(
    x_found: np.ndarray,
    true_minimizers: list[np.ndarray],
    eq_cons: list | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-4,
) -> bool:
    """Return True if x_found is close to any true minimizer and satisfies constraints."""
    x_arr = np.asarray(x_found, dtype=float)
    matches_min = any(
        np.allclose(x_arr, x_true, atol=atol, rtol=rtol) for x_true in true_minimizers
    )

    if eq_cons is not None:
        residuals = np.array([h(x_arr) for h in eq_cons], dtype=float)
        feasible = bool(np.linalg.norm(residuals) <= atol)
        return matches_min and feasible

    return matches_min


RESTART = True
PRINTOUT = False


for case_name, case_info in TEST_CASES.items():
    found_mins = []
    pen_conf: Penalty_Conf | None = None
    if case_info["eq"] is not None:
        pen_conf = Penalty_Conf(case_info["eq"], pen_tol=1e-10)

    for x0 in case_info["starts"]:
        res = non_linear_min(
            case_info["f"],
            x0,
            "BFGS",
            tol=1e-6,
            restart=RESTART,
            printout=PRINTOUT,
            pen_conf=pen_conf,
        )
        found_min = res[0]
        found_mins.append(found_min)

    print("\n\n")
    print("------- RESULT -------- ")
    ok = all(
        check_minimizer(m, case_info["minimizers"], eq_cons=case_info["eq"])
        for m in found_mins
    )
    print(f"NAME: {case_name}")
    print(f"Found mins: {found_mins}")
    print(f"Correct mins: {case_info['minimizers']}")
    print(f"    {'OK!' if ok else 'WRONG...'}")
