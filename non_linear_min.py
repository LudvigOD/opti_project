from collections.abc import Callable

import numpy as np

from bracketing import armijos, bracketing
from function_object import Function_object, make_linear_func
from line_search import golden_section_search_point, wolfe_golden_search


def non_linear_min(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    method: str,
    tol: float,
    restart: bool,
    printout: bool,
) -> tuple[np.ndarray, int, int, float]:

    match method:
        case "DFP":
            _method = _DFP
        case "BFGS":
            _method = _BFGS
        case _:
            raise ValueError("No such method")

    return tuple(_QN(f, x0, _method, tol, restart, printout))


def _DFP(
    g_next: np.ndarray,
    g_crnt: np.ndarray,
    x_next: np.ndarray,
    x_crnt: np.ndarray,
    D_crnt: np.ndarray,
):
    assert all(v.shape == g_next.shape for v in [g_crnt, x_next, x_crnt]), (
        "Shape mismatch for vectors"
    )
    assert D_crnt.shape == (g_next.shape[0], g_next.shape[0]), (
        "Shape mismatch for matrix"
    )
    p_crnt = (x_next - x_crnt)[:, None]
    q_crnt = (g_next - g_crnt)[:, None]

    D_next = (
        D_crnt
        + (p_crnt @ p_crnt.T) / (p_crnt.T @ q_crnt)
        + (D_crnt @ q_crnt @ q_crnt.T @ D_crnt) / (q_crnt.T @ D_crnt @ q_crnt)
    )

    return D_next


def _QN(
    f: Callable[[np.ndarray], float],
    x_start: np.ndarray,
    method: Callable,
    tol,
    restart: bool,
    printout: bool,
    max_iter=500,
):
    """
    tol: uses l2-norm of gradient
    """

    func_obj = Function_object(f)

    x_crnt = x_start
    n = x_crnt.shape[0]

    g_crnt = func_obj.eval_grad(x_start)
    D_crnt = np.eye(n)

    restart_counter = 0
    iter_counter = 0
    g_crnt_norm = np.linalg.norm(g_crnt)
    func_evals = 0
    while g_crnt_norm >= tol:
        if max_iter < iter_counter:
            if printout:
                print("WARNING: Max iteration reached!")
            return x_crnt

        # Restart
        if restart_counter >= n and restart:
            restart_counter = 0
            D_crnt = np.eye(n)

        d_crnt = -D_crnt @ g_crnt

        func_obj_lambda = Function_object(func_obj.get_lambda_func(x_crnt, d_crnt))

        # end = bracketing(func_obj_lambda)
        # lambda_next = golden_section_search_point(func_obj_lambda, 1e-8, 0, end)
        g_0 = (d_crnt.T @ g_crnt).item()
        lambda_next = wolfe_golden_search(func_obj_lambda, armijos(func_obj_lambda, g_0), -0.2*(g_0))
        x_next = x_crnt + lambda_next * d_crnt
        g_next = func_obj.eval_grad(x_next)
        D_next = method(g_next, g_crnt, x_next, x_crnt, D_crnt)

        D_crnt = D_next
        g_crnt = g_next
        x_crnt = x_next
        g_crnt_norm = np.linalg.norm(g_crnt)

        restart_counter += 1
        iter_counter += 1
        func_evals += func_obj_lambda.counter
        if printout: print(f"Iteration {iter_counter}: {func_obj_lambda.counter} evals")
    f_min = func_obj.eval(x_crnt)

    func_evals += func_obj.get_and_reset()

    if printout: print(f"SUCCESS: Found minimizer x:{x_crnt}, f:{f_min}")
    return (
        x_crnt,
        func_evals,
        iter_counter,
        g_crnt_norm,
    )


def _BFGS(
    g_next: np.ndarray,
    g_crnt: np.ndarray,
    x_next: np.ndarray,
    x_crnt: np.ndarray,
    D_crnt: np.ndarray,
):

    assert all(v.shape == g_next.shape for v in [g_crnt, x_next, x_crnt]), (
        "Shape mismatch for vectors"
    )
    assert D_crnt.shape == (g_next.shape[0], g_next.shape[0])

    p_crnt = (x_next - x_crnt)[:, None]
    q_crnt = (g_next - g_crnt)[:, None]

    D_next = D_crnt + (1 / (p_crnt.T @ q_crnt)) * (
        (1 + (q_crnt.T @ D_crnt @ q_crnt) / (p_crnt.T @ q_crnt)) * (p_crnt @ p_crnt.T)
        - D_crnt @ q_crnt @ p_crnt.T
        - p_crnt @ q_crnt.T @ D_crnt
    )

    return D_next
