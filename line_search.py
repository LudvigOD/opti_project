import numpy as np

from function_object import Function_object


def golden_section_search_interval(F: Function_object, tol: float, start, end):
    assert start <= end, "Exception: Start needs to be smaller than end"

    tao = (np.sqrt(5) - 1) / 2
    L = (end - start) * tao
    m_r = start + L
    m_l = end - L
    F_r = F.eval(m_r)
    F_l = F.eval(m_l)

    while end - start >= tol:
        L = L * tao
        if F_r - F_l >= 0:
            end = m_r
            m_r = m_l
            F_r = F_l
            m_l = end - L
            F_l = F.eval(m_l)
        else:
            start = m_l
            m_l = m_r
            F_l = F_r
            m_r = start + L
            F_r = F.eval(m_r)

    return [start, end], F.counter


def golden_section_search_point(
    F: Function_object, tol, start: float = 0.0, end: float = 0.0
):

    I, _ = golden_section_search_interval(F, tol, start, end)

    lamb = (I[0] + I[1]) / 2
    f_lamb = F.eval(lamb)
    if np.isnan(f_lamb) or f_lamb > F.eval(0.0):
        raise RuntimeError("Bad job of the line search!")

    return lamb


def dicho_search(
    F: Function_object, tol: float, start: float, end: float, max_iter: int = 200
):
    for _ in range(max_iter):
        m = (start + end) / 2
        g = F.eval_grad(m)
        if g > 0:
            end = m
        elif g < 0:
            start = m
        else:
            return m, m

        if end - start < tol:
            break

    return [start, end]


def wolfe_golden_search(
    F: Function_object, l0: float, wolfestop: float, alph: float = 2
) -> float:
    """
    Performs a golden section search with Wolfe conditions

    Parameters
    ----------
    F : Function_object
        Function F(λ) to be minimized
    l0 : float
        The starting lambda computed from Armijo's Rule
    wolfestop : float
        Slope threshold for the inner Wolfe condition, -sigma * d.T @ grad(f(x))
    alph : float, optional
        Alpha scaling coefficient for if lambda is left of minimizer (default 2)

    Returns
    -------
    L : float
        Lambda value fulfilling both Wolfe conditions
    """
    a = 0
    lamb = l0
    # Check if inner condition already fulfilled
    if abs(F.eval_grad(lamb)) > wolfestop:
        while F.eval_grad(lamb) < 0:
            # Lambda is on left side of minimizer, slide down until we pass it
            a = lamb
            lamb = alph * lamb
            if abs(F.eval_grad(lamb)) <= wolfestop:
                # We slid right into the stop condition
                return lamb
        # Perform Bisection search on the interval greater than the stop condition
        b = lamb
        lamb = (a + b) / 2
        eps = 1e-3
        while abs(F.eval_grad(lamb)) > wolfestop:
            [a, b], _ = golden_section_search_interval(F, eps, a, b)
            if a + (b - a) / 2 == a:
                print(
                    "WARRNING: Reached precission floor for float64. Ending wolfe search early... Lower tol for non_lin_search to avoid this!"
                )
                break
            lamb = (a + b) / 2
            eps *= 0.1

    return lamb


def wolfe_dicho_search(
    F: Function_object, l0: float, wolfestop: float, alph: float = 2
) -> float:
    """
    Performs a bisection search with Wolfe conditions

    Parameters
    ----------
    F : Function_object
        Derivative F' of the function to be minimized
    l0 : float
        The starting lambda computed from Armijo's Rule
    alph : float, optional
        Alpha scaling coefficient for if lambda is left of minimizer (default 2)

    Returns
    -------
    lamb : float
        Lambda value fulfilling both Wolfe conditions
    """
    a = 0
    lamb = l0
    # Check if inner condition already fulfilled
    if abs(F.eval_grad(lamb)) > wolfestop:
        while F.eval_grad(lamb) < 0:
            # Lambda is on left side of minimizer, slide down until we pass it
            a = lamb
            lamb = alph * lamb
            if abs(F.eval_grad(lamb)) <= wolfestop:
                # We slid right into the stop condition
                return lamb
        # Perform Bisection search on the interval greater than the stop condition
        b = lamb
        lamb = (a + b) / 2
        tol = 1e-3
        while abs(F.eval_grad(lamb)) > wolfestop:
            [a, b] = dicho_search(F, tol, a, b)
            lamb = (a + b) / 2
            tol *= 0.1
            if a + (b - a) / 2 == a:
                print(
                    "WARRNING: Reached precission floor for float64. Ending wolfe search early... Lower tol for non_lin_search to avoid this!"
                )
                break

    return lamb
