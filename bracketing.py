from function_object import Function_object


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


def armijos(
    F: Function_object,
    g_0: float,
    epsilon: float = 0.1,
    lamb: float = 1.0,
    alpha: float = 2.0,
    max_iter: int = 100,
) -> float:

    f_0 = F.eval(0)

    if g_0 >= 0:
        raise ValueError("F'(0) must be negative")

    iter = 0

    while F.eval(alpha * lamb) < (f_0 + epsilon * g_0 * alpha * lamb):
        if iter > max_iter:
            print("WARNING: Max iter reached for left side of armijo_lamb")
            break
        lamb *= alpha
        iter += 1

    iter = 0

    while F.eval(lamb) > f_0 + epsilon * g_0 * lamb:
        if iter > max_iter:
            print("WARNING: Max iter reached for right side of armijo_lamb")
            break
        lamb /= alpha
        iter += 1
    return lamb
