from collections.abc import Callable

import numpy as np

from grad import grad_c, slope_c


class Function_object[T: float | np.ndarray]:
    def __init__(self, f: Callable[[T], float]):
        self.counter = 0
        self.f = f

    def eval(self, x: T):
        self.counter += 1
        return self.f(x)

    def eval_grad(self, x: T) -> T:
        if not isinstance(x, np.ndarray):
            if isinstance(x, float):
                return slope_c(self.eval, x)  # pyright: ignore[reportArgumentType]
            else:
                raise TypeError("You can only use floats or ndarrays")

        return grad_c(self.eval, x)  # pyright: ignore[reportArgumentType]

    def get_and_reset(self):
        c = self.counter
        self._reset()
        return c

    def _reset(self):
        self.counter = 0

    def get_lambda_func(self, x0: np.ndarray, d: np.ndarray):
        assert len(x0) == len(d), "x0 and d does not have the same dimension"

        def lin_f(lamb):
            return self.f(x0 + lamb * d)

        return lin_f


def make_linear_func(f: Callable[[np.ndarray], float], x0: np.ndarray, d: np.ndarray):
    assert len(x0) == len(d), "x0 and d does not have the same dimension"

    def lin_func(lamb: float):
        return f(x0 + lamb * d)

    return lin_func
