"""Four-pass masked inference over a stop-bounded transcript window."""

import hashlib
import numpy as np
import torch
from .data import INTERIOR, to_device
from .posterior import positive_prior, posterior


@torch.inference_mode()
def predict_window(
    model,
    corpus,
    library,
    tx,
    start,
    peptide_end,
    end,
    *,
    kappa,
    n0,
    density_scale=1.0,
    arm="intact",
    baseline=None,
):
    """Aggregate uniquely owned predictions, then update with observed counts.

    Coordinates are zero-based and half-open. The caller supplies the stop-bounded
    scoring end. An unmappable window retains a prior over its peptide bases at
    zero exposure. Use an eval-mode encoder, or a fitted baseline with arm='EB'.
    """
    if not 0 <= start < peptide_end <= end <= corpus.length[tx]:
        raise ValueError("Expected a nonempty peptide inside the transcript window")
    if arm == "EB":
        if baseline is None:
            raise ValueError("EB inference requires fitted baseline priors")
    elif (
        arm not in {"intact", "sequence", "shuffle"} or model is None or model.training
    ):
        raise ValueError(
            "Neural inference requires an eval-mode model and a supported arm"
        )
    offset = corpus.offset[tx]
    positions = np.arange(start, end)
    positions = positions[corpus.mappable[offset + positions] != 0]
    length = len(positions)
    if not length:
        positions = np.arange(start, peptide_end)
    rates, shares, counts = 0.0, np.zeros(3), np.zeros(3)
    owned_bases = 0
    library_stats = corpus.track(library).measure
    device = next(model.parameters()).device if arm != "EB" else None
    for left in np.unique(positions // INTERIOR * INTERIOR):
        for pass_id in range(4):
            seed_bytes = hashlib.blake2s(
                f"{library}/{tx}/{pass_id}".encode(), digest_size=4
            ).digest()
            tile = corpus.tile(
                library,
                tx,
                left,
                int.from_bytes(seed_bytes, "little"),
                1.0,
                "intact" if arm == "EB" else arm,
                pass_id=pass_id,
            )
            use = tile["owned"] & tile["mask"] & (tile["pos"] >= start)
            use &= (
                ((tile["pos"] < end) & tile["mapped"])
                if length
                else (tile["pos"] < peptide_end)
            )
            if not use.any():
                continue
            if arm == "EB":
                output = baseline.predict(tile, arm)
            else:
                heads = model(to_device([tile], device))
                output = {key: heads[key][0].cpu().numpy() for key in ("rate", "alpha")}
            rates += output["rate"][use].sum(dtype=np.float64)
            shares += output["alpha"][use].sum(axis=0, dtype=np.float64)
            if length:
                counts += np.bincount(
                    tile["pos"][use] % 3, weights=tile["count"][use], minlength=3
                )
            owned_bases += int(use.sum())
    if owned_bases != len(positions):
        raise ValueError("Incomplete four-pass coverage")
    exposure = length * library_stats["D"] / 1e6
    prior_rate = rates / owned_bases * density_scale
    prior_share = shares / owned_bases
    if arm == "sequence":
        rate = prior_rate
        frame = positive_prior(prior_share)
        activity = rate * (frame - frame.min())
    else:
        rate, frame, activity = posterior(
            counts, exposure, library_stats["B"], prior_rate, prior_share, kappa, n0
        )
    return dict(
        counts=counts,
        exposure=exposure,
        prior_rate=prior_rate,
        prior_share=prior_share,
        rate=rate,
        frame=frame,
        activity=activity,
    )
