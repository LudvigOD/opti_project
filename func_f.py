import numpy as np

def f(x : np.ndarray) -> float:
    val = x[0]**2 + x[0] * x[1] + 0.5 * x[1]**2 - x[1]
    return val