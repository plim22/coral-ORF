"""Sequence descriptors, locus aggregation and frozen source-feature transforms."""

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

COMPOSITION = ("entropy", "cys_frac", "aromatic_frac", "gravy")
FEATURES = ("aa_length", *COMPOSITION)
# Kyte–Doolittle hydropathy, in the same residue order as the original scorer.
HYDROPATHY = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        (
            1.8,
            2.5,
            -3.5,
            -3.5,
            2.8,
            -0.4,
            -3.2,
            4.5,
            -3.9,
            3.8,
            1.9,
            -3.5,
            -1.6,
            -3.5,
            -4.5,
            -0.8,
            -0.7,
            4.2,
            -0.9,
            -1.3,
        ),
    )
)


def sequence_features(sequence):
    """Length, Shannon entropy (nats), C/FWY fractions and mean hydropathy."""
    if (
        not isinstance(sequence, str)
        or not sequence
        or set(sequence).difference(HYDROPATHY)
    ):
        raise ValueError(
            "Expected a nonempty sequence of standard uppercase amino acids"
        )
    length = len(sequence)
    counts = np.array([sequence.count(aa) for aa in HYDROPATHY])
    frequencies = counts[counts > 0] / length
    return dict(
        aa_length=length,
        entropy=float(-frequencies @ np.log(frequencies)),
        cys_frac=sequence.count("C") / length,
        aromatic_frac=sum(sequence.count(aa) for aa in "FWY") / length,
        gravy=sum(HYDROPATHY[aa] for aa in sequence) / length,
    )


def locus_features(members):
    """Take componentwise medians over distinct protein sequences at each locus."""
    unique = members[["locus_id", "sequence"]].drop_duplicates()
    if unique.isna().any().any():
        raise ValueError("Locus and sequence are required for each member")
    by_sequence = {seq: sequence_features(seq) for seq in unique.sequence.unique()}
    rows = pd.DataFrame([by_sequence[seq] for seq in unique.sequence], columns=FEATURES)
    return (
        rows.groupby(unique.locus_id.to_numpy(), sort=False)
        .median()
        .rename_axis("locus_id")
    )


def translation_percentile(values, reference):
    """Fraction of reference measurements below a value plus half the tied fraction."""
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 1 or not reference.size:
        raise ValueError("Supply a nonempty one-dimensional catalogue reference")
    if any(not np.isfinite(x).all() or (x < 0).any() for x in (values, reference)):
        raise ValueError("Translation measurements must be finite and nonnegative")
    ordered = np.sort(reference)
    return (
        ordered.searchsorted(values, "left") + ordered.searchsorted(values, "right")
    ) / (2 * len(ordered))


def log_lengths(frame):
    length = frame["aa_length"].to_numpy(dtype=float)
    if not np.isfinite(length).all() or (length <= 0).any():
        raise ValueError("Locus lengths must be positive and finite")
    return np.log(length)


def training_knots(length):
    knots = np.quantile(length, [0.0, 1 / 3, 2 / 3, 1.0])
    if len(np.unique(knots)) not in (1, 4):
        knots = np.linspace(knots[0], knots[-1], 4)
    return knots


def design_matrix(frame, knots, expression):
    """Natural cubic basis in log length, with linear continuation beyond the knots."""
    x = log_lengths(frame)
    if knots[0] == knots[-1]:
        basis = np.zeros((len(x), 3))
    else:
        spline = CubicSpline(knots, np.eye(4), bc_type="natural", extrapolate=False)
        basis = spline(np.clip(x, knots[0], knots[-1]))
        for edge, outside in ((knots[0], x < knots[0]), (knots[-1], x > knots[-1])):
            basis[outside] = spline(edge) + (x[outside] - edge)[:, None] * spline(
                edge, 1
            )
        basis = basis[:, 1:]
    parts = [basis, frame[list(COMPOSITION)].to_numpy(dtype=float)]
    if expression:
        q = frame["expression_percentile"].to_numpy(dtype=float)
        if ((q < 0) | (q > 1)).any():
            raise ValueError("Translation percentiles must lie in [0, 1]")
        parts.append(q[:, None])
    raw = np.column_stack(parts)
    if not np.isfinite(raw).all():
        raise ValueError("All model features must be finite")
    return raw
