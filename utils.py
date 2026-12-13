import numpy as np


def pretty_print(
    iteration: int,
    f_evals: float,
    x: np.ndarray,
    f: float,
    lamb: float | None,
    f_grad_norm: float,
):
    np.set_printoptions(precision=8, floatmode="fixed")
    print(f"Iteration {iteration}")
    print(
        f"    f_evals: {f_evals: 3} | x: {x} | f: {f:.8f} {'' if lamb is None else f'| lamb: {lamb:.8f}'} | f_grad_norm: {f_grad_norm:.8f}"
    )


def check_grad(grad: float, tol: float) -> bool:
    return grad < tol


def check_rel_x(
    grad: float, x_prev: np.ndarray | None, x_crnt: np.ndarray, tol: float
) -> bool:
    return bool(
        x_prev is not None
        and np.linalg.norm(x_crnt - x_prev) / np.linalg.norm(x_prev) < tol
    )


def check_comb_term_cond(
    x_prev: np.ndarray | None, x_crnt: np.ndarray, tol: float | None
):
    """
    Returns: True if Tolerence is given and holds, else false
    """

    if tol is None or x_prev is None:
        return False

    return np.linalg.norm(x_crnt - x_prev) < tol * max(np.linalg.norm(x_crnt), 1e-12)
