import csv
from pathlib import Path
import unittest
from coral_s.demo import run


class ExampleTest(unittest.TestCase):
    def test_cpu_demo(self):
        result = run()
        self.assertEqual(result["synthetic_training_loci"], 120)
        self.assertGreater(result["positive_loci"], 0)
        p = result["locus_0_probability_one_opportunity"]
        self.assertAlmostEqual(
            result["locus_0_probability_four_opportunities"], 1 - (1 - p) ** 4
        )
        self.assertEqual(len(result["ranking_scores"]), 4)

    def test_primary_b721_counts(self):
        root = Path(__file__).resolve().parents[1] / "results"
        with (root / "b721_ranking.csv").open() as handle:
            ranks = {
                r["model"]: int(r["recovered"])
                for r in csv.DictReader(handle)
                if r["budget"] == "50"
                and r["aggregation"] in ("native_max", "pooled_Z")
            }
        self.assertEqual(
            ranks, dict(F_pool=21, F_pool_S=67, F_native=34, F_native_S=69)
        )
        with (root / "b721_burden_retention.csv").open() as handle:
            rows = {
                r["model"]: r
                for r in csv.DictReader(handle)
                if float(r["target"]) == 0.95
            }
        self.assertEqual({int(r["positive_retained"]) for r in rows.values()}, {438})
        self.assertEqual(
            int(rows["F_pool"]["candidate_nominated"])
            - int(rows["F_pool_S"]["candidate_nominated"]),
            3244752,
        )
