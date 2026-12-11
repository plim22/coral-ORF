"""Bernoulli complementary log-log negative log likelihood and log-intensity gradient."""

import numpy as np


def positive_loss(z):
    """Evaluate -log(1-exp(-exp(z))) and its derivative across both tails."""
    loss = np.empty_like(z, dtype=float)
    gradient = np.empty_like(loss)
    small = z < -18
    middle = (~small) & (z < np.log(50))
    large = ~(small | middle)
    intensity = np.exp(z[small])
    loss[small] = -z[small] + intensity / 2 - intensity**2 / 24
    gradient[small] = -1 + intensity / 2 - intensity**2 / 12
    intensity = np.exp(z[middle])
    loss[middle] = -np.log(-np.expm1(-intensity))
    gradient[middle] = -intensity / np.expm1(intensity)
    intensity = np.exp(np.minimum(z[large], np.log(746.0)))
    survival = np.exp(-intensity)
    loss[large] = -np.log1p(-survival)
    gradient[large] = -intensity * survival / (1 - survival)
    return loss, gradient


def binary_labels(labels):
    y = np.asarray(labels)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or np.unique(y).size != 2:
        raise ValueError(
            "Fitting requires a binary vector containing both outcome classes"
        )
    return y.astype(bool)


def loss_terms(z, positive, background_weight=1.0):
    loss = np.empty_like(z, dtype=float)
    derivative = np.empty_like(loss)
    loss[positive], derivative[positive] = positive_loss(z[positive])
    loss[~positive] = derivative[~positive] = np.exp(z[~positive]) * background_weight
    return loss, derivative


def source_objective(beta, design, positive, log_opportunities, penalty):
    """Mean locus loss with an unpenalized intercept and ridge-penalized slopes."""
    z = design @ beta + log_opportunities
    if np.any(z[~positive] > 700):
        return np.inf, np.zeros_like(beta)
    loss, derivative = loss_terms(z, positive)
    value = loss.mean() + penalty * (beta[1:] @ beta[1:]) / 2
    gradient = design.T @ derivative / len(positive)
    gradient[1:] += penalty * beta[1:]
    return value, gradient
