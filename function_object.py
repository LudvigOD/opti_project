from collections.abc import Callable

import numpy as np

from grad import grad_c, slope_c


class Function_object[T: float | np.ndarray]:
    """
    Can be a linear function or any other.
    """

    def __init__(self, f: Callable[[T], float], dF: Callable | None = None):
        self.counter = 0
        self.f = f
        self.dF = dF

    def eval(self, x: T):
        self.counter += 1
        return self.f(x)

    def eval_grad(self, x: T) -> T:
        if not isinstance(x, np.ndarray):
            if isinstance(x, float):
                if self.dF is None:
                    return slope_c(self.eval, x)  # pyright: ignore[reportArgumentType]
                return self.dF(x)

            else:
                raise TypeError("You can only use floats or ndarrays")

        return grad_c(self.eval, x)  # pyright: ignore[reportArgumentType]

    def get_and_reset(self):
        c = self.counter
        self._reset()
        return c

    def _reset(self):
        self.counter = 0

    def get_lambda_func(
        self: "Function_object[np.ndarray]", x0: np.ndarray, d: np.ndarray
    ):
        """
        Returns: the linear function in direction d and its derivative
        """

        assert len(x0) == len(d), "x0 and d does not have the same dimension"

        def dF(lamb):
            return d.T @ grad_c(self.eval, x0 + lamb * d)

        def lin_f(lamb):
            return self.eval(x0 + lamb * d)

        return lin_f, dF
