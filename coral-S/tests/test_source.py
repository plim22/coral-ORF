import json
import unittest
import numpy as np
import pandas as pd
from coral_s import (
    SourceModel,
    fit_source,
    locus_features,
    sequence_features,
    translation_percentile,
)
from coral_s.features import design_matrix, training_knots
from coral_s.likelihood import positive_loss, source_objective


class SourceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(30)
        self.f = pd.DataFrame(
            [
                sequence_features(
                    "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=n))
                )
                for n in rng.integers(9, 61, 80)
            ]
        )
        self.f["expression_percentile"] = rng.random(len(self.f))
        self.f["n_exclusive"] = rng.integers(1, 14, len(self.f))
        self.f["label"] = rng.random(len(self.f)) < 0.3

    def test_locus_features_and_reference_ties(self):
        f = locus_features(
            pd.DataFrame(
                {"locus_id": ["a", "a", "a"], "sequence": ["CCCC", "CCCC", "FW"]}
            )
        )
        self.assertEqual(f.at["a", "aa_length"], 3)
        self.assertEqual(f.at["a", "cys_frac"], 0.5)
        self.assertAlmostEqual(f.at["a", "aromatic_frac"], 0.5)
        self.assertAlmostEqual(f.at["a", "entropy"], np.log(2) / 2)
        np.testing.assert_array_equal(
            translation_percentile([0, 1, 2, 4], [1, 1, 3, 3]), [0, 0.25, 0.5, 1]
        )
        with self.assertRaises(ValueError):
            sequence_features("AX*")

    def test_objective_gradient_and_extremes(self):
        rng = np.random.default_rng(14)
        X = np.column_stack([np.ones(6), rng.normal(size=(6, 2))])
        y = np.array([True, False, True, False, True, False])
        log_n = np.log([1, 3, 2, 5, 1, 6])
        beta = np.array([-2.0, 0.2, -0.3])
        loss, grad = source_objective(beta, X, y, log_n, 0.2)
        z = X @ beta + log_n
        expected = np.where(y, -np.log1p(-np.exp(-np.exp(z))), np.exp(z))
        self.assertAlmostEqual(loss, expected.mean() + 0.1 * sum(beta[1:] ** 2))
        fd = [
            (
                source_objective(beta + d, X, y, log_n, 0.2)[0]
                - source_objective(beta - d, X, y, log_n, 0.2)[0]
            )
            / 2e-6
            for d in np.eye(3) * 1e-6
        ]
        np.testing.assert_allclose(fd, grad, atol=1e-8)
        values, derivatives = positive_loss(np.array([-1000.0, 1000.0]))
        np.testing.assert_array_equal(values, [1000.0, 0.0])
        np.testing.assert_array_equal(derivatives, [-1.0, 0.0])

    def test_transform_and_opportunities(self):
        for branch in ("TPM", "density_proxy", "sequence"):
            model = fit_source(self.f, branch=branch)
            scores = model.score(self.f)
            self.assertAlmostEqual(scores.mean(), 0)
            self.assertAlmostEqual(scores.std(), 1)
            empty_scores = model.score(self.f.drop(columns=["label", "n_exclusive"]))
            np.testing.assert_array_equal(scores, empty_scores)
            one = model.observation_probability(self.f, 1)
            four = model.observation_probability(self.f, 4)
            np.testing.assert_allclose(four, 1 - (1 - one) ** 4)
            np.testing.assert_array_equal(model.observation_probability(self.f, 0), 0)
            loaded = SourceModel.from_dict(json.loads(json.dumps(model.to_dict())))
            np.testing.assert_array_equal(scores, loaded.score(self.f))
            if branch == "sequence":
                np.testing.assert_array_equal(
                    scores, model.score(self.f.drop(columns="expression_percentile"))
                )
            else:
                np.testing.assert_allclose(
                    model.score(self.f, bounded=True),
                    np.clip(scores, *np.quantile(scores, [0.01, 0.99])),
                )

    def test_spline_boundaries(self):
        frame = self.f.copy()
        frame["aa_length"] = np.exp([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 5.5, 6.0] * 10)
        design = design_matrix(frame, [2.0, 3.0, 4.0, 5.0], False)[:8, :3]
        np.testing.assert_allclose(design[0] + design[2], 2 * design[1], atol=1e-12)
        np.testing.assert_allclose(design[5] + design[7], 2 * design[6], atol=1e-12)
        np.testing.assert_allclose(
            training_knots(np.array([1, 1, 1, 1, 4.0])), [1, 2, 3, 4]
        )
        np.testing.assert_array_equal(design_matrix(frame, [2.0] * 4, False)[:, :3], 0)

    def test_input_contracts(self):
        with self.assertRaises(ValueError):
            fit_source(self.f.assign(n_exclusive=0), branch="TPM")
        with self.assertRaises(ValueError):
            fit_source(self.f.assign(label=1), branch="sequence")
        with self.assertRaises(ValueError):
            fit_source(self.f.assign(expression_percentile=-1), branch="TPM")
