"""Fit and apply the source-locus model using frozen discovery transforms."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .features import design_matrix, log_lengths, training_knots
from .likelihood import binary_labels, source_objective

BRANCHES = ("TPM", "density_proxy", "sequence")
OPTIONS = dict(maxiter=3000, gtol=1e-8, ftol=1e-14, maxls=50)


@dataclass(frozen=True)
class SourceModel:
    """Numeric state of one fitted model. Score scaling is learned on discovery loci."""

    branch: str
    log_length_knots: tuple
    mean: tuple
    scale: tuple
    theta: tuple
    eta_mean: float
    eta_sd: float
    clip_S_01_99: tuple | None = None

    def __post_init__(self):
        if self.branch not in BRANCHES:
            raise ValueError(f"Unknown source branch: {self.branch}")
        width = 7 if self.branch == "sequence" else 8
        for name, size in (
            ("log_length_knots", 4),
            ("mean", width),
            ("scale", width),
            ("theta", width + 1),
        ):
            values = np.asarray(getattr(self, name), dtype=float)
            if values.shape != (size,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid model parameter: {name}")
            object.__setattr__(self, name, tuple(map(float, values)))
        spacing = np.diff(self.log_length_knots)
        if not ((spacing > 0).all() or (spacing == 0).all()):
            raise ValueError("Length knots must increase or all coincide")
        if (
            min(self.scale) <= 0
            or not np.isfinite([self.eta_mean, self.eta_sd]).all()
            or self.eta_sd <= 0
        ):
            raise ValueError("Invalid discovery scaling")
        if self.clip_S_01_99 is not None:
            bounds = np.asarray(self.clip_S_01_99, dtype=float)
            if (
                bounds.shape != (2,)
                or not np.isfinite(bounds).all()
                or bounds[0] > bounds[1]
            ):
                raise ValueError("Invalid score clipping bounds")
            object.__setattr__(self, "clip_S_01_99", tuple(map(float, bounds)))

    @classmethod
    def from_dict(cls, params):
        """Load this package's JSON fields or a historical full/sequence fit record."""
        fields = (
            "branch",
            "log_length_knots",
            "mean",
            "scale",
            "theta",
            "eta_mean",
            "eta_sd",
        )
        return cls(
            **{key: params[key] for key in fields},
            clip_S_01_99=params.get("clip_S_01_99"),
        )

    def to_dict(self):
        return {
            **{
                key: list(getattr(self, key))
                for key in ("theta", "mean", "scale", "log_length_knots")
            },
            "branch": self.branch,
            "sequence": True,
            "expression": self.branch != "sequence",
            "eta_mean": self.eta_mean,
            "eta_sd": self.eta_sd,
            "length_constant": self.log_length_knots[0] == self.log_length_knots[-1],
            "clip_S_01_99": (
                None if self.clip_S_01_99 is None else list(self.clip_S_01_99)
            ),
        }

    def linear_predictor(self, loci):
        raw = design_matrix(loci, self.log_length_knots, self.branch != "sequence")
        return self.theta[0] + ((raw - self.mean) / self.scale) @ self.theta[1:]

    def score(self, loci, *, bounded=False):
        """Discovery-standardized, opportunity-free S. The primary S is unbounded."""
        scores = (self.linear_predictor(loci) - self.eta_mean) / self.eta_sd
        if bounded:
            if self.clip_S_01_99 is None:
                raise ValueError("This fit has no frozen bounded-score sensitivity")
            scores = np.clip(scores, *self.clip_S_01_99)
        return scores

    def observation_probability(self, loci, opportunities):
        """Probability of at least one accepted observation at the supplied exposure."""
        eta = self.linear_predictor(loci)
        exposure = np.broadcast_to(np.asarray(opportunities, dtype=float), eta.shape)
        if not np.isfinite(exposure).all() or (exposure < 0).any():
            raise ValueError("Exposure must be finite and nonnegative")
        probability = np.zeros_like(eta)
        active = exposure > 0
        z = eta[active] + np.log(exposure[active])
        probability[active] = -np.expm1(-np.exp(np.minimum(z, np.log(746.0))))
        return probability


def fit_source(loci, *, branch, penalty=0.0001):
    """Fit one row per discovery locus with label and positive n_exclusive columns."""
    if branch not in BRANCHES or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Select a supported branch and a finite nonnegative penalty")
    if "locus_id" in loci and (
        loci.locus_id.isna().any() or not loci.locus_id.is_unique
    ):
        raise ValueError("Supply one row per locus")
    y = binary_labels(loci["label"])
    exposure = loci["n_exclusive"].to_numpy(dtype=float)
    if not np.isfinite(exposure).all() or (exposure <= 0).any():
        raise ValueError("Discovery loci require positive finite opportunity counts")
    offset = np.log(exposure)
    knots = training_knots(log_lengths(loci))
    raw = design_matrix(loci, knots, branch != "sequence")
    mean, scale = raw.mean(axis=0), raw.std(axis=0)
    scale[scale == 0] = 1.0
    design = np.column_stack([np.ones(len(loci)), (raw - mean) / scale])
    start = np.zeros(design.shape[1])
    start[0] = np.log(y.mean() / exposure.mean())
    rng = np.random.default_rng(20261108 if branch == "sequence" else 20261030)

    def solve(initial):
        result = minimize(
            source_objective,
            initial,
            args=(design, y, offset, penalty),
            jac=True,
            method="L-BFGS-B",
            options=OPTIONS,
        )
        if (
            not result.success
            or not np.isfinite(result.fun)
            or np.max(np.abs(result.jac)) >= 1e-5
        ):
            raise RuntimeError(f"Source fit did not converge: {result.message}")
        return result

    first = solve(start)
    restart = start if branch == "sequence" else first.x
    second = solve(restart + rng.normal(0, 0.03, len(start)))
    if abs(first.fun - second.fun) >= 1e-8:
        raise RuntimeError("Source fit objectives disagree across starting points")
    best = (
        min((first, second), key=lambda trial: trial.fun)
        if branch == "sequence"
        else first
    )
    eta = best.x[0] + design[:, 1:] @ best.x[1:]
    if np.ptp(eta) == 0 or eta.std() == 0:
        raise ValueError("Constant discovery predictions cannot define standardized S")
    center, sd = float(eta.mean()), float(eta.std())
    bounds = (
        None if branch == "sequence" else np.quantile((eta - center) / sd, [0.01, 0.99])
    )
    return SourceModel(branch, knots, mean, scale, best.x, center, sd, bounds)
