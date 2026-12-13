from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from auxiliary_object import Auxiliary_object
from bracketing import armijos
from function_object import Function_object
from line_search import wolfe_dicho_search, wolfe_golden_search
from utils import check_comb_term_cond, check_grad, check_rel_x, pretty_print


@dataclass
class Penalty_Conf:
    eq_constraints: list[Callable[[np.ndarray], float]]
    pen_version: Literal["abs", "2nd_deg"] = "2nd_deg"
    mu: float = 1.0
    mu_update_f: Callable[[float], float] = lambda mu: mu * 2
    pen_tol: float = 1e-6


def non_linear_min(
    f: Callable[[np.ndarray], float],
    x0: np.ndarray,
    method: str,
    tol: float,
    restart: bool,
    printout: bool,
    pen_conf: Penalty_Conf | None = None,
    comb_term_cond: None | float = None,
    # tol_version: Literal["grad_norm", "x_rel"] = "grad_norm",
) -> tuple[np.ndarray, float, int, int, float]:
    """
    tol: Is either the |grad| < tol tolerance, or penalty < tol
    comb_term_cond: Also takes a tolerence for x_rel termination condition.

    Returns:
        found minimizer, function value for minimizer, function evals, iterations, gradient norm for minimizer
    """

    match method:
        case "DFP":
            _method = _DFP
        case "BFGS":
            _method = _BFGS
        case _:
            raise ValueError("No such method")

    func_obj = Function_object(f)
    if pen_conf is None:
        return _QN(func_obj, x0, _method, tol, comb_term_cond, restart, printout)

    aux_obj = Auxiliary_object(
        func_obj, pen_conf.mu, pen_conf.eq_constraints, pen_conf.pen_version
    )

    return _iterate_over_mu(
        aux_obj,
        x0,
        _method,
        restart,
        printout,
        tol,
        comb_term_cond,
        pen_conf.pen_tol,
        pen_conf.mu_update_f,
    )


def _iterate_over_mu(
    aux_obj: Auxiliary_object,
    x_start: np.ndarray,
    method: Callable,
    restart: bool,
    printout: bool,
    tol: float,
    comb_term_cond: float | None,
    pen_tol: float,
    mu_update_f: Callable[[float], float],
    outer_max_iter: int = 50,
):
    """
    aux_obj: An auxiliary object, see file
    x_start: x0
    method: Either DFP or BFGS
    ...
    tol: The tolerence for the inner QN minimizing problem
    pen_tol: The tolerence for the auxiliary function, stops when pen_tol > latest value of P(x)
    mu_update_f: the strcitly increasing function for updating mu
    outer_max_iter: The max amount of iteration for calculating the auxiliary function
    """

    assert outer_max_iter > 0, "Cannot set outer_max_iter to < 1"
    outer_iter_count = 0
    inner_iter_count = 0
    total_func_evals = 0
    x_crnt = x_start
    y_crnt = aux_obj.eval(x_crnt)
    g_crnt_norm = None

    while (
        outer_iter_count == 0 or aux_obj.lts_p_val >= pen_tol
    ) and outer_max_iter > outer_iter_count:
        x_crnt, y_crnt, func_evals, iter_counter, g_crnt_norm = _QN(
            aux_obj, x_crnt, method, tol, comb_term_cond, restart, printout
        )

        outer_iter_count += 1
        inner_iter_count += iter_counter
        total_func_evals += func_evals

        aux_obj.update_mu(mu_update_f)

    assert g_crnt_norm is not None, "Something went wrong, g_crnt_norm is None"

    return (x_crnt, y_crnt, total_func_evals, inner_iter_count, g_crnt_norm)


def _QN(
    func_obj: Function_object | Auxiliary_object,
    x_start: np.ndarray,
    method: Callable,
    tol,
    comb_term_cond: float | None,
    restart: bool,
    printout: bool,
    max_iter=500,
):
    """
    tol: uses l2-norm of gradient
    """

    x_prev = None
    x_crnt = x_start
    n = x_crnt.shape[0]

    g_crnt = func_obj.eval_grad(x_start)
    D_crnt = np.eye(n)

    restart_counter = 0
    iter_counter = 0
    g_crnt_norm = np.linalg.norm(g_crnt)
    # func_evals = 0
    while not check_grad(g_crnt_norm, tol) and not check_comb_term_cond(
        x_prev, x_crnt, comb_term_cond
    ):
        if max_iter < iter_counter:
            if printout:
                print("WARNING: Max iteration reached!")
            return (
                x_crnt,
                func_obj.eval(x_crnt),
                func_obj.get_and_reset(),
                iter_counter,
                g_crnt_norm.item(),
            )

        # Restart
        if restart_counter >= n and restart:
            restart_counter = 0
            D_crnt = np.eye(n)

        d_crnt = -D_crnt @ g_crnt

        lin_f, dF = func_obj.get_lambda_func(x_crnt, d_crnt)

        func_obj_lambda = Function_object(lin_f, dF)

        g_0 = (d_crnt.T @ g_crnt).item()
        # lambda_next = wolfe_golden_search(
        #     func_obj_lambda,
        #     armijos(func_obj_lambda, g_0, 0.1),
        #     -0.9 * (g_0),
        # )
        lambda_next = wolfe_dicho_search(
            func_obj_lambda,
            armijos(
                func_obj_lambda,
                g_0,
                0.1,
            ),
            -0.9 * (g_0),
        )
        x_prev = x_crnt
        x_next = x_crnt + lambda_next * d_crnt
        g_next = func_obj.eval_grad(x_next)
        D_next = method(g_next, g_crnt, x_next, x_crnt, D_crnt)

        D_crnt = D_next
        g_crnt = g_next
        x_crnt = x_next
        g_crnt_norm = np.linalg.norm(g_crnt)

        restart_counter += 1
        iter_counter += 1
        # func_evals += func_obj_lambda.counter
        if printout:
            pretty_print(
                iter_counter,
                func_obj.counter,
                x_crnt,
                func_obj.eval(x_crnt),
                lambda_next,
                g_crnt_norm.item(),
            )
            # print(f"Iteration {iter_counter}: | {func_obj_lambda.counter} evals")
    f_min = func_obj.eval(x_crnt)

    func_evals = func_obj.get_and_reset()

    if printout:
        pretty_print(
            iter_counter,
            func_obj.counter,
            x_crnt,
            f_min,
            None,
            g_crnt_norm.item(),
        )
        # print(f"SUCCESS: Found minimizer x:{x_crnt}, f:{f_min}")
    return (
        x_crnt,
        func_obj.eval(x_crnt),
        func_evals,
        iter_counter,
        g_crnt_norm.item(),
    )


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

    if p_crnt.T @ q_crnt <= 0:
        return D_crnt

    D_next = (
        D_crnt
        + (p_crnt @ p_crnt.T) / (p_crnt.T @ q_crnt)
        - (D_crnt @ q_crnt @ q_crnt.T @ D_crnt) / (q_crnt.T @ D_crnt @ q_crnt)
    )

    return D_next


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

    if q_crnt.T @ p_crnt <= 0:
        return D_crnt

    D_next = D_crnt + (1 / (p_crnt.T @ q_crnt)) * (
        (1 + (q_crnt.T @ D_crnt @ q_crnt) / (p_crnt.T @ q_crnt)) * (p_crnt @ p_crnt.T)
        - D_crnt @ q_crnt @ p_crnt.T
        - p_crnt @ q_crnt.T @ D_crnt
    )

    return D_next
