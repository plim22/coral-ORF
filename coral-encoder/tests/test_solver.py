"""Independent high-accuracy two-logit reference for the registered fixtures."""

import numpy as np
from scipy.optimize import minimize
from coral_encoder.posterior import positive_prior, frame_map, posterior


def reference(k, B, a, n0):
    def loss(z):
        soft = np.r_[z, 0.0]
        x = np.exp(soft - soft.max())
        x /= x.sum()
        p = B @ x
        grad = B.T @ (k / p) + n0 * a / x
        return -k @ np.log(p) - n0 * a @ np.log(x), -(x * (grad - x @ grad))[:2]

    opt = minimize(
        loss, np.log(a[:2] / a[2]), jac=True, method="BFGS", options={"gtol": 1e-10}
    )
    z = np.r_[opt.x, 0.0]
    x = np.exp(z - z.max())
    return x / x.sum()


def check():
    quiet = np.array([0.98, 0.01, 0.01])
    B = np.array([[0.74, 0.12, 0.14], [0.14, 0.74, 0.12], [0.12, 0.14, 0.74]])
    max_error = 0.0
    for k in (np.zeros(3), np.array([0.1, 2.9, 4.7]), np.array([700.0, 310.0, 0.1])):
        for bleed in (B, np.eye(3), np.full((3, 3), 1 / 3)):
            for raw in (quiet, np.array([0, 0.45, 0.55])):
                a = positive_prior(raw)
                result = frame_map(k, bleed, raw, 10.0)
                if k.sum() == 0 or np.all(bleed == 1 / 3):
                    np.testing.assert_array_equal(result, a)
                if np.array_equal(bleed, np.eye(3)):
                    np.testing.assert_allclose(
                        result, (k + 10 * a) / (k.sum() + 10), atol=1e-9
                    )
                max_error = max(
                    max_error, float(np.max(abs(result - reference(k, bleed, a, 10.0))))
                )
    assert max_error < 1e-7, max_error
    empty = posterior(np.zeros(3), 0, B, 0.02, quiet, 3.0, 10.0)[0]
    zero = posterior(np.zeros(3), 20, B, 0.02, quiet, 3.0, 10.0)[0]
    assert empty == 0.02 and zero < empty
    return dict(
        fixtures=18,
        independent_max_abs=max_error,
        empty_rate=empty,
        measured_zero_rate=zero,
    )


import unittest


class SolverTest(unittest.TestCase):
    def test_against_independent_optimizer(self):
        self.assertEqual(check()["fixtures"], 18)
