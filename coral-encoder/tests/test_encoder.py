from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch
from coral_encoder.baseline import fit_baselines
from coral_encoder.data import Corpus, to_device
from coral_encoder.demo import run_demo, write_example
from coral_encoder.inference import predict_window
from coral_encoder.losses import span_terms
from coral_encoder.model import Encoder
from coral_encoder.regions import UTR5


class EncoderTest(unittest.TestCase):
    def setUp(self):
        self.folder = TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        torch.set_num_threads(1)
        torch.manual_seed(9)

    def test_demo_crosses_the_tile_seam(self):
        report = run_demo(self.root)
        self.assertEqual(report["masked_target_mass"], 3.75)
        self.assertEqual(report["visible_molecule_mass"], 0.0)
        self.assertEqual(report["window_frame_counts"], [0.0, 3.75, 1.25])
        self.assertTrue(np.isfinite(report["one_update_loss"]))
        self.assertAlmostEqual(sum(report["posterior_frame_share"]), 1.0, places=5)
        self.assertGreater(report["posterior_density_cpm_per_nt"], 0.0)

    def test_shuffle_preserves_region_frame_totals_after_dropout(self):
        corpus = Corpus(write_example(self.root))
        mask = np.zeros(1600, dtype=np.uint8)
        mask[500:560] = 1
        moved = False
        for seed in (7, 13, 17):
            vectors = {}
            for arm in ("intact", "shuffle"):
                tiles = [
                    corpus.tile("example", 0, left, seed, 1.0, arm, mask=mask)
                    for left in (0, 720, 1440)
                ]
                vectors[arm] = np.concatenate(
                    [np.expm1(t["visible"][t["owned"]]) for t in tiles]
                )
            moved |= not np.array_equal(vectors["intact"], vectors["shuffle"])
            groups = np.repeat([0, 1, 2], [1000, 480, 120]) * 3 + np.arange(1600) % 3
            totals = [np.bincount(groups, weights=v) for v in vectors.values()]
            np.testing.assert_allclose(*totals, atol=1e-6)
        self.assertTrue(moved)

    def test_frame_rotation_and_masked_inputs(self):
        corpus = Corpus(write_example(self.root))
        tile = corpus.tile("example", 0, 720, 33, 1.0, pass_id=0)
        batch = to_device([tile], "cpu")
        model = Encoder().eval()
        with torch.no_grad():
            base = model(batch)
            altered = batch["visible"].clone()
            altered[batch["mask"]] = 999
            shifted = model(dict(batch, pos=batch["pos"] + 1, visible=altered))
        self.assertEqual(base["alpha"].shape, (1, 1024, 3))
        torch.testing.assert_close(base["alpha"].roll(1, dims=-1), shifted["alpha"])
        torch.testing.assert_close(base["rate"], shifted["rate"])
        torch.testing.assert_close(base["shape"], shifted["shape"])

    def test_bleed_direction_and_zero_span_gradient(self):
        bleed = torch.tensor(
            [[0.74, 0.12, 0.14], [0.14, 0.74, 0.12], [0.12, 0.14, 0.74]]
        )
        counts = torch.tensor([[5.0, 0, 0, 0, 0, 0]])
        tile = dict(
            span=torch.tensor([[1, 1, 1, 2, 2, 2]]),
            pos=torch.arange(6)[None],
            count=counts,
            region=torch.full((1, 6), UTR5),
            B=bleed[None],
            D=torch.tensor([1e6]),
        )
        latent = torch.tensor([0.7, 0.2, 0.1])
        rate = torch.ones((1, 6), requires_grad=True)
        out = dict(rate=rate, alpha=latent.expand(1, 6, 3), shape=torch.zeros((1, 6)))
        terms, _, weights, mass = span_terms(out, tile, 4.0)
        torch.testing.assert_close(terms[0, 0], -(bleed @ latent)[0].log())
        torch.testing.assert_close(mass, torch.tensor([5.0, 0.0]))
        torch.testing.assert_close(weights, torch.tensor([3.0, 3.0]))
        terms[1, 2].backward()
        self.assertTrue(torch.all(rate.grad[0, 3:] > 0))

    def test_empirical_fit_and_unmappable_window(self):
        corpus = Corpus(write_example(self.root))
        schedule = pd.DataFrame([dict(gsm="example", tx=0, left=720, seed=1, d=1.0)])
        baseline, dispersion, amplitude = fit_baselines(corpus, schedule)
        self.assertGreater(dispersion, 0.0)
        self.assertGreater(amplitude, 0.0)
        model = Encoder().eval()
        seq = predict_window(
            model, corpus, "example", 0, 710, 737, 770, kappa=5, n0=2, arm="sequence"
        )
        np.testing.assert_allclose(seq["frame"], seq["prior_share"], atol=1e-6)
        self.assertEqual(seq["prior_rate"], seq["rate"])
        corpus.mappable = np.zeros_like(corpus.mappable)
        p = predict_window(
            None,
            corpus,
            "example",
            0,
            710,
            737,
            770,
            kappa=5,
            n0=2,
            arm="EB",
            baseline=baseline,
        )
        self.assertEqual(p["exposure"], 0)
        np.testing.assert_array_equal(p["counts"], np.zeros(3))
        self.assertAlmostEqual(p["rate"], p["prior_rate"])
