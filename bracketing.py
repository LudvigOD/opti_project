from function_object import Function_object

from grad import grad_c


def bracketing(
    F: Function_object, b: float = 1, alpha: float = 2, k_max: int = 50
) -> float:
    """
    Brackets the function F between 0 and b,
    such that the interval (0,b) contains a minimizer for F
    """

    f_0 = F.eval(0)
    while F.eval(b) > f_0:
        b /= alpha

    k = 0
    while F.eval(b) < f_0 and k < k_max:
        k += 1
        b *= alpha
    if F.eval(b) < f_0:
        raise RuntimeError("minimizer may not exist")
    return b
<<<<<<< HEAD


def armijos(F: Callable[[float], float], epsilon: float = 1e-4, b: float = 1, alpha: float = 2) -> float:

    f_0 = F(0)
    g_0 = grad_c(F, 0)
    #ska kanske vara derivative istället för grad?

    if g_0 >= 0:
        raise ValueError("F'(0) must be negative")

    while F(alpha*b) < (f_0 + epsilon*g_0*alpha*b):
        b *= alpha

    while F(b) > f_0 + epsilon*g_0*b:
        b /= alpha
    return b
=======
>>>>>>> DFP_branch
