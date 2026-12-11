import unittest
import numpy as np
import pandas as pd
from scipy.special import expit
from coral_s.mhcflurry import (
    B721_HEAD,
    PresentationHead,
    _head_objective,
    _Routes,
    fit_head,
    nomination_cutoff,
    presentation_logit,
    score_ablations,
)


class MHCflurryTest(unittest.TestCase):
    def setUp(self):
        self.routes = pd.DataFrame(
            dict(
                observation=["p", "q", "p", "p", "q", "r", "s"],
                source=["a", "b", "c", "a", "c", "b", "a"],
                presentation_logit=[-3.0, -5.0, -1.0, -3.0, 2.0, -4.0, -2.0],
                annotation_weight=[0.25, 0.6, 1.0, 0.75, 1.0, 1.0, 1.0],
                source_score=[1.0, 0.5, -1.0, 1.0, -1.0, 0.5, 1.0],
            )
        )

    def test_four_scoring_arms(self):
        result = score_ablations(self.routes)
        self.assertEqual(
            set(result.sources.columns),
            {"F_pool", "F_pool_S", "F_native", "F_native_S"},
        )
        for arm in result.sources:
            native = arm.startswith("F_native")
            slope = B721_HEAD.gamma if arm.endswith("_S") else 0.0
            h = []
            for source, group in self.routes.query("observation=='p'").groupby(
                "source"
            ):
                route = group.presentation_logit + slope * group.source_score
                expected = (
                    expit(max(route))
                    if native
                    else np.log(sum(group.annotation_weight * np.exp(route)))
                    + B721_HEAD.pooled_intercept
                )
                self.assertAlmostEqual(result.sources.loc[("p", source), arm], expected)
                h.append(expected)
            stored = result.observations.loc[(arm, "p")]
            self.assertAlmostEqual(
                stored.ranking_score, max(h) if native else np.logaddexp.reduce(h)
            )
            self.assertAlmostEqual(stored.nomination_score, max(h))
        pd.testing.assert_frame_equal(
            result.observations,
            score_ablations(self.routes.sample(frac=1, random_state=2)).observations,
        )
        zero = score_ablations(self.routes, PresentationHead(0.5, 0))
        for arm in ("F_native", "F_pool"):
            np.testing.assert_array_equal(zero.sources[arm], zero.sources[arm + "_S"])

    def test_fit_and_analytic_gradient(self):
        outcomes = pd.DataFrame(
            dict(label=[1, 0, 0, 1], weight_alpha_025=[1, 0.3, 0.2, 1]),
            index=["r", "p", "q", "s"],
        )
        learned = fit_head(self.routes, outcomes)
        groups = _Routes(self.routes)
        ordered = outcomes.loc[groups.ids]

        def evaluate(params):
            return _head_objective(
                *params,
                groups,
                ordered.label.to_numpy(bool),
                ordered.weight_alpha_025.to_numpy(),
            )

        self.assertAlmostEqual(
            evaluate([learned.pooled_intercept, 0])[1][0], 0, places=5
        )
        self.assertAlmostEqual(
            evaluate([learned.pooled_intercept, learned.gamma])[1][1], 0, places=5
        )
        point = np.array([0.6, -0.2])
        fd = [
            (evaluate(point + d)[0] - evaluate(point - d)[0]) / 2e-6
            for d in np.eye(2) * 1e-6
        ]
        np.testing.assert_allclose(fd, evaluate(point)[1], atol=1e-8)
        with self.assertRaises(ValueError):
            fit_head(self.routes, outcomes.iloc[:-1])

    def test_presentation_inputs_and_cutoffs(self):
        logits = presentation_logit([1.0, 50_000.0, 100_000.0], [0.0, 1.0, 0.0])
        np.testing.assert_allclose(
            logits,
            [
                -6.36100196056382 + 10.535335602782537,
                -6.36100196056382 + 3.8024391032192715,
                -6.36100196056382,
            ],
        )
        with self.assertRaises(ValueError):
            presentation_logit(-1, 0.3)
        with self.assertRaises(ValueError):
            score_ablations(self.routes.assign(annotation_weight=0))
        self.assertEqual(nomination_cutoff(np.arange(221), [], 0.95), 10.0)
        self.assertEqual(
            nomination_cutoff(np.arange(221) + 10, np.arange(184), 0.95), 9.0
        )
        self.assertEqual(nomination_cutoff([1, 2], [], 0.95), -np.inf)
