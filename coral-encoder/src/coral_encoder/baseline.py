"""Cleavage-aware empirical Bayes (EB) and the visible-count B3 comparator."""

from dataclasses import dataclass
import numpy as np
import torch
from .config import MODEL
from .data import to_device
from .model import Encoder
from .losses import span_terms


def labels(b):
    region = np.where(b["host"] < 3, 0, np.where(b["host"] == 3, 1, 2))
    ix = np.flatnonzero((b["host"] < 3) & b["valid"])
    origin = (int(b["pos"][ix[0]]) - int(b["host"][ix[0]])) % 3 if len(ix) else 0
    # Only host CDS uses annotation-relative frame. UTRs use transcript frame.
    origins = np.where(region == 0, origin, 0)
    phase = (b["pos"] - origins) % 3
    sequence = b["seq"]
    # Triplet beginning at each candidate P-site, with an explicit unknown codon.
    next1, next2 = np.roll(sequence, -1), np.roll(sequence, -2)
    codon = np.where(
        (sequence < 4) & (next1 < 4) & (next2 < 4),
        16 * sequence + 4 * next1 + next2,
        64,
    )
    codon[-2:] = 64
    return region, origins, phase, region * 195 + phase * 65 + codon


def fit_baselines(corpus, schedule):
    """Fit the empirical priors and common loss scales on training draws only."""
    schedule = schedule.iloc[: MODEL["baseline_fit_tiles"]]
    if schedule.empty:
        raise ValueError("At least one training draw is required")
    numerator = np.zeros(585)
    exposure = np.zeros(585)
    counts = {}
    operators = {}
    calibration = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(MODEL["seed"])
        net = Encoder().eval()
    for i, r in enumerate(schedule.itertuples()):
        b = corpus.tile(r.gsm, r.tx, r.left, r.seed, r.d)
        region, _, phase, keys = labels(b)
        valid = b["owned"] & b["mapped"]
        numerator += np.bincount(keys[valid], weights=b["count"][valid], minlength=585)
        exposure += np.bincount(keys[valid], minlength=585) * b["D"] / 1e6
        counts.setdefault(r.gsm, np.zeros((3, 3)))
        counts[r.gsm] += np.bincount(
            (3 * region + phase)[valid], weights=b["count"][valid], minlength=9
        ).reshape(3, 3)
        operators[r.gsm] = b["B"].astype(float)
        if i < MODEL["calibration_training_tiles"]:
            calibration.append(b)
    # EM on observed region/frame counts under each contributing library's B.
    alpha = np.full((3, 3), 1 / 3)
    for _ in range(1000):
        total = np.ones_like(alpha)
        for gsm, k in counts.items():
            bleed = operators[gsm]
            total += alpha * ((k / (alpha @ bleed.T).clip(1e-15)) @ bleed)
        new = total / total.sum(1, keepdims=True)
        if np.max(abs(new - alpha)) < 1e-10:
            break
        alpha = new
    mag = (numerator.reshape(3, -1).sum(1) + 1) / (exposure.reshape(3, -1).sum(1) + 1)
    codon_rate = (numerator + 30 * np.repeat(mag, 195)) / (exposure + 30)
    stats = np.zeros((len(MODEL["dispersion_grid"]), 3))
    total_spans = 0
    with torch.no_grad():
        for i in range(0, len(calibration), 8):
            b = to_device(calibration[i : i + 8], "cpu")
            output = net(b)
            for j, r in enumerate(MODEL["dispersion_grid"]):
                parts, _, weights, _ = span_terms(output, b, r)
                stats[j] += (parts.double() * weights[:, None]).sum(0).numpy()
            total_spans += len(parts)
    mean = stats / total_spans
    if not np.isfinite(mean).all():
        raise ValueError("Invalid dispersion calibration")
    selected = int(np.argmin(mean[:, 2]))
    amplitude = float(np.clip(mean[selected, :2].sum() / mean[selected, 2], 0.0001, 1))
    return (
        Baselines(alpha, mag, codon_rate),
        MODEL["dispersion_grid"][selected],
        amplitude,
    )


@dataclass
class Baselines:
    """Training-set region/frame priors and codon rates for EB and B3."""

    alpha: np.ndarray
    mag: np.ndarray
    codons: np.ndarray

    def predict(self, b, arm="B3"):
        if arm not in {"EB", "B3"}:
            raise ValueError("Expected EB or B3")
        region, origin, phase, codon = labels(b)
        alpha = self.alpha.copy()
        rate = self.mag[region].copy()
        shape = np.log(self.codons[codon])
        if arm == "B3":
            visible = b["mapped"] & b["valid"] & ~b["mask"]
            raw = np.expm1(b["visible"].astype(float)) * float(b["D"] * b["d"]) / 1e6
            for reg in range(3):
                ix = visible & (region == reg)
                if not ix.any():
                    continue
                k = np.bincount(phase[ix], weights=raw[ix], minlength=3)
                prior = alpha[reg].copy()
                B = b["B"]
                for _ in range(15):
                    a = alpha[reg]
                    alpha[reg] = (
                        10 * prior + a * (B.T @ (k / (B @ a).clip(1e-15)))
                    ) / (10 + k.sum())
                number = ix.sum() * float(b["D"] * b["d"]) / 1e6
                local = (k.sum() + 10 * self.mag[reg]) / (number + 10)
                sel = region == reg
                rate[sel] = local
                rc = np.bincount(codon[ix], weights=raw[ix], minlength=585)
                exp = (
                    np.bincount(codon[ix], minlength=585) * float(b["D"] * b["d"]) / 1e6
                )
                shape[sel] = np.log(((rc + 30 * self.codons) / (exp + 30))[codon[sel]])
        frame = np.arange(3)[None, :] - origin[:, None]
        return dict(
            alpha=alpha[region[:, None], frame % 3].astype("f4"),
            rate=rate.astype("f4"),
            shape=shape.astype("f4"),
        )
