import numpy as np

from function_object import Function_object


def golden_section_search_interval(F: Function_object, tol: float, start, end):
    assert start < end, "Exception: Start needs to be smaller than end"

    tao = (np.sqrt(5) - 1) / 2
    L = (end - start) * tao
    m_r = start + L
    m_l = end - L
    F_r = F.eval(m_r)
    F_l = F.eval(m_l)
    N = 2

    while end - start >= tol:
        L = L * tao
        N += 1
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

    return [start, end], N


def golden_section_search_point(
    F: Function_object, tol, start: float = 0, end: float = 0
):

    I, _ = golden_section_search_interval(F, tol, start, end)

    lamb = (I[0] + I[1]) / 2
    if np.isnan(F.eval(lamb)) or F.eval(lamb) > F.eval(0.0):
        raise RuntimeError("Bad job of the line search!")

    return lamb
