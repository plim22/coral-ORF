import csv
import json
import math
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parents[1] / "results"


class GateTest(unittest.TestCase):
    def test_recompute_three_seed_rule(self):
        contract = json.loads((RESULTS / "stage2_contract.json").read_text())
        recorded = json.loads((RESULTS / "stage2_decision.json").read_text())
        with (RESULTS / "stage2_seeds.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual([int(r["seed"]) for r in rows], contract["seeds"])
        decisions = []
        for row in rows:
            values = {
                k: float(v) for k, v in row.items() if k not in ("decision", "seed")
            }
            self.assertTrue(all(math.isfinite(v) for v in values.values()))
            passed = (
                values["min_calibrated_beta50"] > 0
                and values["decoder_intact"]
                < min(values["decoder_b3"], values["decoder_shuffle"])
                and values["sparse_delta_mse"] < 0
                and values["dense_delta_mse"] <= 0.0001
            )
            expected = "pass" if passed else "fail"
            self.assertEqual(expected, row["decision"])
            self.assertEqual(expected, recorded["evidence"][row["seed"]]["decision"])
            self.assertGreater(values["dense_utr5_delta_mse"], 0)
            decisions.append(passed)
        self.assertEqual(all(decisions), recorded["numerical_pass"])
