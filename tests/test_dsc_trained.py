"""Numerical checks for the tiny trained source-code predictor."""
import unittest

import numpy as np

from benchmarks.bench_dsc_trained import WINDOW, forward, gradients, initialise, score


class TestTrainedReuse(unittest.TestCase):
    def test_gradient_in_each_parameter_group(self):
        rng = np.random.default_rng(0)
        params = initialise(rng, dim=4)
        x = rng.integers(0, 5, (8, WINDOW))
        y = rng.integers(0, 5, len(x))

        def loss():
            probs = forward(params, x)[0]
            return -np.log(probs[np.arange(len(y)), y]).mean()

        for p, grad in zip(params, gradients(params, x, y)):
            index = np.unravel_index(np.abs(grad).argmax(), p.shape)
            original = p[index]
            eps = 1e-5
            p[index] = original + eps
            plus = loss()
            p[index] = original - eps
            minus = loss()
            p[index] = original
            self.assertAlmostEqual((plus - minus) / (2 * eps), grad[index], delta=1e-8)

    def test_prediction_and_loss_after_edits(self):
        params = initialise(np.random.default_rng(3))
        original = bytes(range(100))
        cached = score(params, original)
        for new in (original, original[:17], original[:25] + b"hello" + original[25:],
                    original[5:], original + b"!", original[:32] + b"X" + original[33:],
                    b"x" * 2300, b"prefix" + original * 3):
            reference = score(params, new)
            self.assertEqual(reference.shape, (len(new) - WINDOW, 2))
            for method in ("prefix", "local"):
                result = score(params, new, (original, cached), method)
                np.testing.assert_array_equal(result[:, 0], reference[:, 0])
                np.testing.assert_allclose(result[:, 1], reference[:, 1], atol=1e-12, rtol=0)
        # A different target after the same context must change the score.
        replaced = score(params, original[:-1] + b"?", (original, cached), "local")
        self.assertEqual(replaced[-1, 0], cached[-1, 0])
        self.assertNotEqual(replaced[-1, 1], cached[-1, 1])
