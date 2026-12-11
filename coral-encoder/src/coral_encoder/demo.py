"""Run the five-read boundary example through the installed CPU package."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch
from .config import CorpusPaths
from .data import Corpus, to_device
from .inference import predict_window
from .model import Encoder
from .train import update


def write_example(root):
    """Write a minimal prepared corpus that can be read by the normal loader."""
    reference, tracks = root / "reference", root / "tracks"
    library = tracks / "example"
    reference.mkdir(parents=True)
    library.mkdir(parents=True)
    length = 1600
    pd.DataFrame(
        [
            dict(
                index=0,
                offset=0,
                length=length,
                cds_start=1000,
                cds_end=1480,
                biotype="protein_coding",
            )
        ]
    ).to_csv(reference / "transcripts.tsv", sep="\t", index=False)
    pos = np.arange(length)
    np.asarray(pos % 4, dtype="u1").tofile(reference / "sequence.u8")
    np.asarray(
        np.where(pos < 1000, 3, np.where(pos < 1480, (pos - 1000) % 3, 4)), dtype="u1"
    ).tofile(reference / "host.u8")
    np.ones(length, dtype="u1").tofile(reference / "mappable.u8")
    np.save(library / "classes.npy", np.array([[0, 719, 0, 5, 1, 13]], dtype=np.uint32))
    np.save(library / "pointers.npy", np.array([0, 1], dtype=np.int64))
    np.save(library / "kernels.npy", np.array([[0.25, 0, 0.75]]))
    np.save(library / "host_mass.npy", np.array([5.0]))
    measurement = dict(
        track_mode="full_compatible_transcript_v2",
        D=3_000_000,
        B=[[0.74, 0.12, 0.14], [0.14, 0.74, 0.12], [0.12, 0.14, 0.74]],
    )
    (library / "measurement.json").write_text(json.dumps(measurement))
    return CorpusPaths(reference, tracks)


def run_demo(root, weights=None):
    torch.manual_seed(33027)
    torch.set_num_threads(1)
    corpus = Corpus(write_example(root))
    model = Encoder()
    if weights is not None:
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("weights", state))
    mask = np.zeros(1600, dtype=np.uint8)
    mask[720:780] = 1
    tile = corpus.tile("example", 0, 720, 33, 1.0, mask=mask, corrupt=False)
    target = float(tile["count"][tile["span"] > 0].sum())
    visible = float(np.expm1(tile["visible"]).sum() * tile["D"] / 1e6)
    if target != 3.75 or visible != 0.0:
        raise RuntimeError(
            "Five-read projection disagrees with the expected boundary counts"
        )
    # A supplied checkpoint exercises frozen inference on the same synthetic reads.
    result = dict(
        initialization="seeded example" if weights is None else "supplied weights",
        masked_target_mass=target,
        visible_molecule_mass=visible,
    )
    if weights is None:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
        result["one_update_loss"] = update(
            model, optimizer, [to_device([tile], "cpu")], 0.25, 0.28163157518973486
        )
    prediction = predict_window(
        model.eval(), corpus, "example", 0, 710, 737, 770, kappa=500.0, n0=5.0
    )
    np.testing.assert_allclose(prediction["counts"], [0, 3.75, 1.25])
    result.update(
        window_frame_counts=prediction["counts"].tolist(),
        posterior_frame_share=prediction["frame"].round(6).tolist(),
        posterior_density_cpm_per_nt=float(prediction["rate"]),
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        help="Use a frozen encoder state dictionary or selected checkpoint",
    )
    args = parser.parse_args()
    with TemporaryDirectory(prefix="coral-example-") as folder:
        print(json.dumps(run_demo(Path(folder), args.weights), indent=2))
