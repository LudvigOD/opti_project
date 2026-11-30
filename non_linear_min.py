from typing import Callable, Tuple
import numpy as np
from grad import grad_c
from line_search import golden_section_search_point
from bracketing import bracketing


def non_linear_min(f : Callable[[np.ndarray], float],
    x0 : np.ndarray, 
    method : str, 
    tol : float,
    restart : bool, 
    printout : bool) -> Tuple[np.ndarray, int, int, float]:
    
    match method:
        case "DFP":
            _method = _DFP
        case "BFGS":
            _method = _BFGS
        case _:
            raise ValueError("No such method")
        
    
    return tuple(_QN(f, x0, _method, tol, restart, printout))
    



def _DFP(g_next: np.ndarray, g_crnt: np.ndarray, x_next:np.ndarray, x_crnt: np.ndarray, D_crnt: np.ndarray):
    assert all(v.shape == g_next.shape for v in [g_crnt, x_next, x_crnt]), "Shape mismatch for vectors"
    assert D_crnt.shape == (g_next.shape[0], g_next.shape[0]), "Shape mismatch for matrix"
    p_crnt = (x_next - x_crnt)[:,None]
    q_crnt = (g_next - g_crnt)[:,None]
    
    D_next = D_crnt + (p_crnt @ p_crnt.T) / (p_crnt.T @ q_crnt) + (D_crnt @ q_crnt @ q_crnt.T @ D_crnt) / (q_crnt.T @ D_crnt @ q_crnt)

    return D_next
    
def _QN(f: Callable[[np.ndarray], float], x_start: np.ndarray, method: Callable, tol, restart: bool, printout: bool, max_iter = 500):

    """
    tol: uses l2-norm of gradient
    """


    x_crnt = x_start
    n = x_crnt.shape[0]

    g_crnt = grad_c(f, x_start)
    D_crnt = np.eye(n)


    restart_counter = 0
    iter_counter = 0
    while np.linalg.norm(g_crnt) >= tol:

        if(max_iter < iter_counter):
            if printout: print("WARNING: Max iteration reached!")
            return x_crnt
        
        # Restart
        if restart_counter == n and restart:
            restart_counter = 0
            d_crnt = np.eye(n)
        else:
            d_crnt = -D_crnt @ g_crnt
            


        F = lambda lamb, x_crnt=x_crnt, d_crnt=d_crnt: f(x_crnt + lamb * d_crnt)
        end = bracketing(F)
        lambda_next = golden_section_search_point(F, 1e-8, 0, end)
        x_next = x_crnt + lambda_next * d_crnt
        g_next = grad_c(f, x_next)
        D_next = method(g_next, g_crnt, x_next, x_crnt, D_crnt)

        
        D_crnt = D_next
        g_crnt = g_next
        x_crnt = x_next

        restart_counter += 1
        iter_counter += 1
    f_min = f(x_crnt)
    if printout: print(f"SUCCESS: Found minimizer x:{x_crnt}, f:{f_min}")
    # x value, total func evals, iterations, norm of gradient at x
    return x_crnt, 0, iter_counter, 0
    

    
def _BFGS(g_next: np.ndarray, g_crnt: np.ndarray, x_next: np.ndarray, x_crnt: np.ndarray, D_crnt: np.ndarray):
    
    assert all(v.shape == g_next.shape for v in [g_crnt, x_next, x_crnt]), "Shape mismatch for vectors"
    assert D_crnt.shape == (g_next.shape[0], g_next.shape[0])
    
    p_crnt = (x_next - x_crnt)[:,None]
    q_crnt = (g_next - g_crnt)[:,None]

    D_next = D_crnt + (1 / (p_crnt.T @ q_crnt)) * ((1 + (q_crnt.T @ D_crnt @ q_crnt) / (p_crnt.T @ q_crnt))* (p_crnt @ p_crnt.T)- D_crnt @ q_crnt @ p_crnt.T- p_crnt @ q_crnt.T @ D_crnt)
    
    return D_next