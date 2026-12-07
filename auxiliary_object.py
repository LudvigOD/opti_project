from collections.abc import Callable
from typing import Literal

import numpy as np

from function_object import Function_object
from grad import grad_c, slope_c


class Auxiliary_object:
    """
    Cannot be a lambda functin used to find the minimum, slope wont work correctly
    """

    def __init__(
        self,
        func_obj: Function_object,
        mu: float,
        eq_constraints: list[Callable] = [],
        pen_version: Literal["abs", "2nd_deg"] = "2nd_deg",
    ):
        """
        func_obj: obj that holds the main objective function
        eq_contsraint: consists of equality constraint functions of form F(x) = 0
        pen_version: sum(|h_i|) or sum(h_i^2)
        """
        self.counter = 0
        self.mu = mu
        self._eq_constraints = eq_constraints
        self._f_obj = func_obj

        self.lts_p_val = None
        self.lts_f_val = None

        if pen_version == "2nd_deg":
            self._pen_f = self._2nd_aux
        else:
            self._pen_f = self._abs_aux

    def _2nd_aux(self, x):
        if len(self._eq_constraints) == 0:
            return 0
        return np.sum(np.square([y(x) for y in self._eq_constraints]))

    def _abs_aux(self, x):
        if len(self._eq_constraints) == 0:
            return 0
        return np.sum(np.abs([y(x) for y in self._eq_constraints]))

    def eval(self, x: np.ndarray):
        self.counter += 1
        P_val = self._pen_f(x)
        f_val = self._f_obj.f(x)
        self.lts_p_val = P_val
        self.lts_f_val = f_val
        return f_val + self.mu * P_val

    def eval_grad(self, x: np.ndarray):
        # if not isinstance(x, np.ndarray):
        #     if isinstance(x, float):
        #         return slope_c(self.eval, x)  # pyright: ignore[reportArgumentType]

        #     else:
        #         raise TypeError("You can only use floats or ndarrays")

        return grad_c(self.eval, x)  # pyright: ignore[reportArgumentType]

    def get_and_reset(self):
        c = self.counter
        self._reset()
        return c

    def _reset(self):
        self.counter = 0

    def get_lambda_func(self, x0: np.ndarray, d: np.ndarray):
        """
        Returns: the linear function in direction d and its derivative
        """

        assert len(x0) == len(d), "x0 and d does not have the same dimension"

        def dF(lamb):
            return d.T @ grad_c(self.eval, x0 + lamb * d)

        def lin_f(lamb):
            return self.eval(x0 + lamb * d)

        return lin_f, dF

    def update_mu(self, update_func: Callable[[float], float]):
        self.mu = update_func(self.mu)
