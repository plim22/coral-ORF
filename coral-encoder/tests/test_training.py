from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import numpy as np
import pandas as pd
import torch
from coral_encoder import train
from coral_encoder.data import Corpus, to_device
from coral_encoder.demo import write_example
from coral_encoder.model import Encoder


class TrainingTest(unittest.TestCase):
    def test_effective_batch_gradient(self):
        with TemporaryDirectory() as folder:
            corpus = Corpus(write_example(Path(folder)))
            masks = np.zeros((2, 1600), dtype=np.uint8)
            masks[:, 720:780] = 1
            masks[1, 810:830] = 1
            tiles = [
                corpus.tile("example", 0, 720, 7, 1.0, mask=m, corrupt=False)
                for m in masks
            ]
            torch.set_num_threads(1)
            torch.manual_seed(13)
            a, b = Encoder(), Encoder()
            b.load_state_dict(a.state_dict())

            def step(net, chunks):
                opt = torch.optim.SGD(net.parameters(), lr=0.01)
                return train.update(net, opt, chunks, 0.25, 0.28)

            combined = step(a, [to_device(tiles, "cpu")])
            split = step(b, [to_device([t], "cpu") for t in tiles])
            self.assertAlmostEqual(combined, split, places=5)
            for x, y in zip(a.parameters(), b.parameters()):
                torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)

    def test_resume_keeps_selection_and_rejects_changed_inputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = write_example(root)
            draw = pd.DataFrame(
                [dict(gsm="example", tx=0, left=720, seed=s, d=1.0) for s in (12, 13)]
            )
            schedule, select = root / "train.tsv", root / "select.tsv"
            draw.to_csv(schedule, sep="\t", index=False)
            draw.assign(a=720, b=747, region=["utr5", "shifted"]).to_csv(
                select, sep="\t", index=False
            )
            args = [
                "--reference",
                str(paths.reference),
                "--tracks",
                str(paths.tracks),
                "--schedule",
                str(schedule),
                "--selection",
                str(select),
                "--steps",
                "2",
                "--batch",
                "1",
                "--microbatch",
                "1",
                "--save-every",
                "1",
                "--validate-every",
                "1",
                "--dispersion",
                ".25",
                "--amplitude-weight",
                ".28",
                "--output",
            ]
            torch.set_num_threads(1)
            train.main(args + [str(root / "full")])
            atomic = train.atomic_save

            def interrupt_after_checkpoint(path, state):
                atomic(path, state)
                if path.name == "resume.pt" and state["step"] == 1:
                    raise InterruptedError()

            with (
                patch.object(train, "atomic_save", interrupt_after_checkpoint),
                self.assertRaises(InterruptedError),
            ):
                train.main(args + [str(root / "resumed")])
            train.main(args + [str(root / "resumed")])
            read = lambda p: torch.load(p, map_location="cpu", weights_only=True)
            for file, key in [("selected.pt", "weights"), ("resume.pt", "model")]:
                full, resumed = (
                    read(root / which / file) for which in ("full", "resumed")
                )
                self.assertEqual(full["step"], resumed["step"])
                for name, weight in full[key].items():
                    torch.testing.assert_close(
                        weight, resumed[key][name], rtol=0, atol=0
                    )
            draw.assign(seed=[99, 13]).to_csv(schedule, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "Resume inputs differ"):
                train.main(args + [str(root / "resumed")])
