import unittest

import numpy as np

from auxiliary_object import Auxiliary_object
from bracketing import armijos, bracketing
from function_object import Function_object
from grad import grad_c, jacobian_c, slope_c
from line_search import (
    golden_section_search_interval,
    golden_section_search_point,
    wolfe_golden_search,
)
from non_linear_min import _BFGS, _DFP, non_linear_min
from rosenbrock import rosenbrock


class TestAll(unittest.TestCase):
    def test_numeric_derivatives(self):
        self.assertAlmostEqual(slope_c(lambda x: x**2, 3.0), 6.0, delta=1e-6)

        point = np.array([3.0, -4.0])
        np.testing.assert_allclose(
            grad_c(lambda x: np.sum(x**2), point),
            np.array([6.0, -8.0]),
            atol=1e-6,
        )

        def vector_function(x):
            return np.array([x[0] ** 2 + x[1], x[0] * x[1]])

        np.testing.assert_allclose(
            jacobian_c(vector_function, np.array([2.0, 3.0])),
            np.array([[4.0, 1.0], [3.0, 2.0]]),
            atol=1e-6,
        )

    def test_function_object_evaluation_and_directional_derivative(self):
        function = Function_object(lambda x: x**2)
        self.assertEqual(function.eval(2.0), 4.0)
        self.assertAlmostEqual(function.eval_grad(3.0), 6.0, delta=1e-6)
        self.assertEqual(function.get_and_reset(), 3)
        self.assertEqual(function.counter, 0)

        objective = Function_object(lambda x: np.sum(x**2))
        line_function, line_derivative = objective.get_lambda_func(
            np.array([2.0, -1.0]), np.array([-1.0, 1.0])
        )
        self.assertAlmostEqual(line_function(0.5), 2.5, places=12)
        self.assertAlmostEqual(line_derivative(0.5), -4.0, delta=1e-6)

    def test_penalty_objective(self):
        objective = Function_object(lambda x: np.sum(x**2))
        penalty = Auxiliary_object(
            objective,
            3.0,
            [lambda x: np.sum(x) - 1.0],
        )
        self.assertAlmostEqual(penalty.eval(np.array([1.0, 1.0])), 5.0)
        self.assertEqual(penalty.get_and_reset(), 1)

        penalty.update_mu(lambda mu: mu * 2)
        self.assertEqual(penalty.mu, 6.0)

        absolute_penalty = Auxiliary_object(
            objective,
            3.0,
            [lambda x: x[0]],
            "abs",
        )
        self.assertAlmostEqual(absolute_penalty.eval(np.array([-2.0])), 10.0)

    def test_bracketing_and_line_searches(self):
        function = Function_object(lambda value: (value - 3.0) ** 2)
        upper = bracketing(function)
        self.assertGreaterEqual(upper, 3.0)
        self.assertGreaterEqual(function.eval(upper), function.eval(0.0))

        line_objective = Function_object(lambda value: (value - 0.25) ** 2)
        interval, _ = golden_section_search_interval(line_objective, 1e-6, -1.0, 1.0)
        self.assertLessEqual(interval[0], 0.25)
        self.assertGreaterEqual(interval[1], 0.25)

        point = golden_section_search_point(
            Function_object(lambda value: (value - 0.25) ** 2),
            1e-6,
            -1.0,
            1.0,
        )
        self.assertAlmostEqual(point, 0.25, delta=2e-6)

        armijo_function = Function_object(lambda value: (value - 0.25) ** 2)
        armijo_point = armijos(armijo_function, -0.5)
        self.assertAlmostEqual(armijo_point, 0.25)

        wolfe_function = Function_object(
            lambda value: (value - 0.25) ** 2,
            lambda value: 2 * (value - 0.25),
        )
        wolfe_point = wolfe_golden_search(wolfe_function, 0.125, 0.1)
        self.assertAlmostEqual(wolfe_point, 0.25)

    def test_quasi_newton_updates(self):
        expected_inverse_hessian = np.diag([0.5, 1.0])
        gradient_at_start = np.zeros(2)
        gradient_at_next = np.array([2.0, 0.0])
        point_at_start = np.zeros(2)
        point_at_next = np.array([1.0, 0.0])
        initial_inverse_hessian = np.eye(2)

        for update in (_DFP, _BFGS):
            with self.subTest(method=update.__name__):
                np.testing.assert_allclose(
                    update(
                        gradient_at_next,
                        gradient_at_start,
                        point_at_next,
                        point_at_start,
                        initial_inverse_hessian,
                    ),
                    expected_inverse_hessian,
                    atol=1e-12,
                )

    def test_optimizers_find_known_quadratic_minimum(self):
        def objective(x):
            return (x[0] - 1.0) ** 2 + 2.0 * (x[1] + 2.0) ** 2

        true_minimizer = np.array([1.0, -2.0])
        for method in ("DFP", "BFGS"):
            with self.subTest(method=method):
                found_minimizer, evaluations, iterations, gradient_norm = (
                    non_linear_min(
                        objective,
                        np.array([4.0, 3.0]),
                        method,
                        1e-6,
                        True,
                        False,
                    )
                )
                print(
                    f"{method}: true minimizer={true_minimizer}, "
                    f"found minimizer={found_minimizer}"
                )
                np.testing.assert_allclose(found_minimizer, true_minimizer, atol=1e-5)
                self.assertGreater(evaluations, 0)
                self.assertGreater(iterations, 0)
                self.assertLess(gradient_norm, 1e-6)

    def test_rosenbrock_known_minimum(self):
        true_minimizer = np.array([1.0, 1.0])
        self.assertAlmostEqual(rosenbrock(true_minimizer), 0.0, places=12)
        self.assertGreater(rosenbrock(np.array([0.0, 0.0])), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
