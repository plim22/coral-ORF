"""Masked span objectives for ribosome profiling counts."""

import torch
from .config import SAMPLING
from .regions import OTHER, UTR5, NONCODING, UTR3, INTERIOR, MIXED


def nb_nll(counts, mean, dispersion):
    """Negative-binomial loss for fractional counts at a given mean exposure."""
    dispersion = torch.as_tensor(dispersion, device=counts.device, dtype=counts.dtype)
    return (
        torch.lgamma(dispersion)
        + torch.lgamma(counts + 1)
        - torch.lgamma(counts + dispersion)
        + dispersion * torch.log1p(mean / dispersion)
        + counts * (torch.log(dispersion + mean) - torch.log(mean.clamp_min(1e-30)))
    )


def static_span_regions(counts):
    """Classify spans using only static annotation and their mappable-base counts."""
    total = counts.sum(1)
    cryptic = counts[:, UTR5 : NONCODING + 1]
    dominant, subtype = cryptic.max(1)
    labels = torch.full_like(total, OTHER)
    labels = torch.where(2 * counts[:, INTERIOR] >= total, INTERIOR, labels)
    labels = torch.where(2 * counts[:, UTR3] >= total, UTR3, labels)
    cryptic_label = torch.where(2 * dominant >= total, subtype + UTR5, MIXED)
    labels = torch.where(2 * cryptic.sum(1) >= total, cryptic_label, labels)
    rules = SAMPLING["regions"]
    weights = torch.full_like(total, rules["default_span_weight"], dtype=torch.float32)
    weights[labels == UTR3] = rules["utr3_span_weight"]
    weights[(labels == MIXED) | ((labels >= UTR5) & (labels <= NONCODING))] = rules[
        "cryptic_span_weight"
    ]
    return labels, weights


def span_terms(outputs, tile, dispersion):
    """Reduce nucleotide outputs to one three-term loss per supervised span.

    Average the latent frame shares over mappable, owned bases in the span.
    B has observed frames on its rows and latent frames on its columns.
    Project the average through the measured B of the source library before
    scoring observed, unthinned frame counts. Downweight spans below five reads.
    A second cross-entropy scores relative positions within supported frames.
    The negative-binomial term scores total count at full library exposure,
    including spans with zero counts. Return terms, labels, weights and mass.
    """
    # Each sample/span gets a distinct segment. Segment zero holds unused bases
    # and is excluded from every reduction, including padded halos.
    batch, _ = tile["span"].shape
    stride = int(tile["span"].max().item()) + 1
    segment = (
        tile["span"] + torch.arange(batch, device=tile["span"].device)[:, None] * stride
    ).flatten()
    phase = tile["pos"].remainder(3).flatten()
    groups = batch * stride

    def accumulate(v, index, n):
        return v.new_zeros(n).scatter_add_(0, index, v)

    counts = tile["count"].flatten().float()
    density = outputs["rate"].flatten()
    lengths = accumulate(torch.ones_like(counts), segment, groups)
    rate = accumulate(density, segment, groups) / lengths.clamp_min(1)
    alpha = torch.stack(
        [accumulate(a.flatten(), segment, groups) for a in outputs["alpha"].unbind(-1)],
        1,
    ) / lengths[:, None].clamp_min(1)
    observed = torch.einsum(
        "bij,bsj->bsi", tile["B"], alpha.view(batch, stride, 3)
    ).reshape(-1, 3)
    frame_group = segment * 3 + phase
    frame_counts = accumulate(counts, frame_group, groups * 3).reshape(-1, 3)
    n = frame_counts.sum(1)
    frame = (
        -(frame_counts * observed.clamp_min(1e-12).log()).sum(1)
        / n.clamp_min(1e-12)
        * (n / 5).clamp_max(1)
    )
    logits = outputs["shape"].flatten()
    max_logit = logits.new_full((groups * 3,), -torch.inf).scatter_reduce_(
        0, frame_group, logits.detach(), reduce="amax"
    )
    centered = logits - max_logit[frame_group]
    log_normalizer = (
        accumulate(centered.exp(), frame_group, groups * 3).clamp_min(1e-30).log()
    )
    position_ce = accumulate(
        counts * (log_normalizer[frame_group] - centered), frame_group, groups * 3
    ).reshape(-1, 3) / frame_counts.clamp_min(1e-12)
    weight = frame_counts.log1p() * (frame_counts >= 2)
    within = (weight * position_ce).sum(1) / weight.sum(1).clamp_min(1e-12)
    exposure = lengths * tile["D"].repeat_interleave(stride) / 1e6
    magnitude = nb_nll(n.double(), (rate * exposure).double(), dispersion).float()
    active = (torch.arange(groups, device=segment.device) % stride != 0) & (lengths > 0)
    result = torch.stack((frame, within, magnitude), 1)[active]
    index = segment * (INTERIOR + 1) + tile["region"].flatten().long()
    bases = accumulate(torch.ones_like(index), index, groups * (INTERIOR + 1)).reshape(
        groups, -1
    )[active]
    labels, weights = static_span_regions(bases)
    return result, labels, weights, n[active]


def span_losses(outputs, tile, dispersion, amplitude_weight, *, region_weighted=True):
    parts, _, weights, _ = span_terms(outputs, tile, dispersion)
    losses = parts[:, 0] + parts[:, 1] + amplitude_weight * parts[:, 2]
    return ((losses * weights).sum() if region_weighted else losses.sum()), parts
