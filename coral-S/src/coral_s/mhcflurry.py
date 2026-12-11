"""Matched MHCflurry presentation ablations with and without the source score."""

from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .likelihood import binary_labels, loss_terms


def presentation_logit(affinity_nm, processing_score):
    """Reconstruct the archived MHCflurry 2.2.0 with-flanks linear predictor."""
    nm = np.asarray(affinity_nm, dtype=float)
    ap = np.asarray(processing_score, dtype=float)
    if not np.isfinite(nm).all() or (nm <= 0).any():
        raise ValueError("Allele-specific affinity must be positive and finite (nM)")
    if not np.isfinite(ap).all() or ((ap < 0) | (ap > 1)).any():
        raise ValueError("Route processing scores must lie in [0, 1]")
    affinity = np.clip(1 - np.log(nm) / np.log(50_000), 0, 1)
    return -6.36100196056382 + 10.535335602782537 * affinity + 3.8024391032192715 * ap


@dataclass(frozen=True)
class PresentationHead:
    pooled_intercept: float
    gamma: float

    def __post_init__(self):
        if not np.isfinite([self.pooled_intercept, self.gamma]).all():
            raise ValueError("Presentation head parameters must be finite")


# Published integration-stage parameters. Both +S arms use the same slope.
B721_HEAD = PresentationHead(0.4396766041525416, 0.5141298463525918)


def _logsumexp(values, starts, group):
    maximum = np.maximum.reduceat(values, starts)
    total = np.add.reduceat(np.exp(values - maximum[group]), starts)
    return maximum + np.log(total)


class _Routes:
    """Group repeated occurrences by observation and source, once per table."""

    def __init__(self, frame):
        if frame.empty or frame[["observation", "source"]].isna().any().any():
            raise ValueError(
                "Supply identified observations and sources for every route"
            )
        rows = frame.sort_values(["observation", "source"])
        obs, src = rows.observation.to_numpy(), rows.source.to_numpy()
        pair_start = np.r_[True, (obs[1:] != obs[:-1]) | (src[1:] != src[:-1])]
        self.starts = np.flatnonzero(pair_start)
        self.pair_group = np.cumsum(pair_start) - 1
        pairs = rows.iloc[self.starts]
        self.pairs = pd.MultiIndex.from_frame(pairs[["observation", "source"]])
        pair_obs = pairs.observation.to_numpy()
        obs_start = np.r_[True, pair_obs[1:] != pair_obs[:-1]]
        self.obs_starts = np.flatnonzero(obs_start)
        self.obs_group = np.cumsum(obs_start) - 1
        self.ids = pd.Index(pair_obs[self.obs_starts], name="observation")
        logits, weights, score = (
            rows[col].to_numpy(dtype=float)
            for col in ["presentation_logit", "annotation_weight", "source_score"]
        )
        if (
            not all(np.isfinite(col).all() for col in (logits, weights, score))
            or (weights <= 0).any()
        ):
            raise ValueError(
                "Supply finite logits and S, and positive finite annotation weights"
            )
        self.source_score = score[self.starts]
        if not np.array_equal(score, self.source_score[self.pair_group]):
            raise ValueError("S must be constant within an observation–source pair")
        self.pool = _logsumexp(logits + np.log(weights), self.starts, self.pair_group)
        self.native = np.maximum.reduceat(logits, self.starts)


@dataclass
class AblationScores:
    sources: pd.DataFrame
    observations: pd.DataFrame


def score_ablations(routes, head=B721_HEAD):
    """Return source scores H, observation ranking scores Z and nomination scores M."""
    groups = _Routes(routes)
    shift = head.gamma * groups.source_score
    pooled = head.pooled_intercept + groups.pool
    sources = pd.DataFrame(
        {
            "F_pool": pooled,
            "F_pool_S": pooled + shift,
            "F_native": expit(groups.native),
            "F_native_S": expit(groups.native + shift),
        },
        index=groups.pairs,
    )
    observations = {}
    for arm in sources:
        h = sources[arm].to_numpy()
        maximum = np.maximum.reduceat(h, groups.obs_starts)
        ranking = (
            _logsumexp(h, groups.obs_starts, groups.obs_group)
            if arm.startswith("F_pool")
            else maximum
        )
        observations[arm] = pd.DataFrame(
            dict(ranking_score=ranking, nomination_score=maximum), index=groups.ids
        )
    return AblationScores(
        sources, pd.concat(observations, names=["arm", "observation"])
    )


def _head_objective(b0, gamma, groups, positive, weight):
    logits = groups.pool + b0 + gamma * groups.source_score
    z = _logsumexp(logits, groups.obs_starts, groups.obs_group)
    if np.any(z[~positive] > 700):
        return np.inf, np.zeros(2)
    # The derivative of log summed intensity is the responsibility-weighted S.
    responsibility = np.exp(logits - z[groups.obs_group])
    dz_dgamma = np.add.reduceat(responsibility * groups.source_score, groups.obs_starts)
    loss, dz = loss_terms(z, positive, weight[~positive])
    n = positive.sum()
    gradient = np.array([dz.sum(), dz @ dz_dgamma]) / n
    gradient[1] += 0.01 * gamma
    return loss.sum() / n + 0.005 * gamma**2, gradient


def fit_head(routes, outcomes):
    """Fit pooled b0 at zero gamma, freeze b0, then estimate a shared S slope.

    Outcomes are indexed by peptide–experiment observation ID. Background weights
    already include alpha=0.25, positive/unlabelled mass ratio and inverse inclusion.
    Each positive contributes one unweighted observation to the likelihood.
    """
    groups = _Routes(routes)
    if (
        not outcomes.index.is_unique
        or len(outcomes) != len(groups.ids)
        or not groups.ids.isin(outcomes.index).all()
    ):
        raise ValueError("Supply exactly one outcome for every observation")
    outcomes = outcomes.loc[groups.ids]
    positive = binary_labels(outcomes["label"])
    weight = outcomes["weight_alpha_025"].to_numpy(dtype=float)
    if (
        not np.isfinite(weight).all()
        or (weight < 0).any()
        or not weight[~positive].any()
    ):
        raise ValueError(
            "Expected finite nonnegative weights with positive background mass"
        )

    def fit_parameter(index, fixed, start):
        def objective(x):
            b0, gamma = (x[0], fixed) if index == 0 else (fixed, x[0])
            value, gradient = _head_objective(b0, gamma, groups, positive, weight)
            return value, gradient[index : index + 1]

        result = minimize(
            objective,
            [start],
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=1500, gtol=1e-8, ftol=1e-14, maxls=50),
        )
        if (
            not result.success
            or not np.isfinite(result.fun)
            or abs(result.jac[0]) >= 1e-5
        ):
            raise RuntimeError(f"Presentation head did not converge: {result.message}")
        return result

    b0 = float(fit_parameter(0, 0.0, -5.0).x[0])
    trials = [fit_parameter(1, b0, start) for start in (0.0, -0.5, 0.5)]
    if np.ptp([trial.fun for trial in trials]) >= 1e-8:
        raise RuntimeError(
            "Presentation slope objectives disagree across starting points"
        )
    return PresentationHead(b0, float(min(trials, key=lambda t: t.fun).x[0]))


def nomination_cutoff(positive_scores, known_orf_maxima, target=0.95):
    """Frozen historical cutoff; boundary ties pass and small positive sets pass through."""
    positives = np.sort(np.asarray(positive_scores, dtype=float))
    orfs = np.sort(np.asarray(known_orf_maxima, dtype=float))
    if (
        positives.ndim != 1
        or orfs.ndim != 1
        or not len(positives)
        or not np.isfinite(positives).all()
        or not np.isfinite(orfs).all()
        or not 0 < target <= 1
    ):
        raise ValueError(
            "Expected finite calibration vectors, positives and target in (0, 1]"
        )
    rank = int((1 - Fraction(str(target))) * (len(positives) + 1))
    positive_cut = positives[rank - 1] if rank else -np.inf
    orf_cut = orfs[len(orfs) // 20] if len(orfs) else np.inf
    return float(min(positive_cut, orf_cut))
