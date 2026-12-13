import numpy as np
def pretty_print(iteration:int, f_evals: float, x: np.ndarray, f:float, lamb: float | None, f_grad_norm: float):
    np.set_printoptions(precision=8,floatmode="fixed")
    print(f"Iteration {iteration}")
    print(f"    f_evals: {f_evals: 3} | x: {x} | f: {f:8.8f} {"" if lamb is None else f"| lamb: {lamb:8.8f}"} | f_grad_norm: {f_grad_norm:8.8f}")