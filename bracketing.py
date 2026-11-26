from typing import Callable


def bracketing(F: Callable[[float], float], b: float = 1, alpha: float = 2, k_max: int = 50) -> float:
    """
    Brackets the function F between 0 and b,
    such that the interval (0,b) contains a minimizer for F
    """
    f_0 = F(0)
    while F(b) > f_0:
        b /= alpha

    k = 0
    while F(b) < f_0 and k < k_max:
        k += 1
        b *= alpha
    if F(b) < f_0:
        raise RuntimeError("minimizer may not exist")
    return b