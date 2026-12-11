"""Three-frame simplex MAP with float64 likelihood calculations."""

import numpy as np
from .config import FRAME_MAP


def positive_prior(x):
    """Project frame shares onto the simplex with the contracted positive floor."""
    x = np.asarray(x, dtype=float)
    if (
        x.shape[-1] != 3
        or not np.isfinite(x).all()
        or (x < 0).any()
        or not np.allclose(x.sum(-1), 1, atol=1e-6)
    ):
        raise ValueError("Expected three finite nonnegative prior shares")
    x = x / x.sum(-1, keepdims=True)
    floor = FRAME_MAP["prior_floor"]
    y = x - floor
    sorted_y = np.sort(y, axis=-1)[..., ::-1]
    offsets = (sorted_y.cumsum(-1) - (1 - 3 * floor)) / np.arange(1, 4)
    active = (sorted_y > offsets).sum(-1)
    theta = np.take_along_axis(offsets, (active - 1)[..., None], axis=-1)
    return np.where(
        (x.min(-1) >= floor)[..., None], x, np.maximum(y - theta, 0) + floor
    )


def frame_map(k, B, prior, n0):
    """Newton solve in two free simplex coordinates, with feasible Armijo steps."""
    if not np.isfinite(n0) or n0 <= 0:
        raise ValueError("n0 must be strictly positive")
    k = np.asarray(k, float)
    a = positive_prior(prior)
    B = np.asarray(B, float)
    if (
        k.shape != a.shape
        or B.shape[-2:] != (3, 3)
        or not np.isfinite(k).all()
        or (k < 0).any()
    ):
        raise ValueError("Invalid count or operator dimensions")
    if (
        (B < 0).any()
        or not np.isfinite(B).all()
        or not np.allclose(B.sum(-2), 1)
        or not np.allclose(B.sum(-1), 1)
    ):
        raise ValueError("Expected doubly stochastic bleed")
    shape = k.shape
    k = k.reshape(-1, 3)
    a = a.reshape(-1, 3)
    Bs = np.broadcast_to(B, shape[:-1] + (3, 3)).reshape(-1, 3, 3)
    ans = a.copy()
    active = np.flatnonzero((k.sum(1) > 0) & (np.ptp(Bs, axis=2).max(1) > 1e-14))
    for off in range(0, len(active), 8192):
        ids = active[off : off + 8192]
        local = ans[ids].copy()
        weights = n0 * a[ids]
        counts = k[ids]
        bleed = Bs[ids]
        for _ in range(120):
            p = np.einsum("bij,bj->bi", bleed, local)
            grad = np.einsum("bi,bij->bj", counts / p, bleed) + weights / local
            g = grad[:, :2] - grad[:, 2, None]
            # The third share is one minus the first two. Subtracting the
            # third bleed column gives the Jacobian in these free coordinates.
            jac = bleed[:, :, :2] - bleed[:, :, 2, None]
            h = np.einsum("bij,bik,bi->bjk", jac, jac, counts / p**2)
            prior_h = weights / local**2
            h += prior_h[:, 2, None, None]
            h[:, 0, 0] += prior_h[:, 0]
            h[:, 1, 1] += prior_h[:, 1]
            det = h[:, 0, 0] * h[:, 1, 1] - h[:, 1, 0] ** 2
            u = (h[:, 1, 1] * g[:, 0] - h[:, 0, 1] * g[:, 1]) / det
            v = (h[:, 0, 0] * g[:, 1] - h[:, 1, 0] * g[:, 0]) / det
            delta = np.stack([u, v, -u - v], 1)
            if np.max(np.abs(delta)) < 1e-10:
                break
            # Stay strictly inside the simplex, then backtrack until the
            # increase in log posterior meets the Armijo condition.
            feasible = np.full_like(delta, np.inf)
            np.divide(-0.99 * local, delta, out=feasible, where=delta < 0)
            step = np.minimum(1, feasible.min(1))[:, None]
            projected = np.einsum("bij,bj->bi", bleed, delta)
            expected = (g * delta[:, :2]).sum(1)
            for _ in range(50):
                gain = (
                    counts * np.log1p(step * projected / p)
                    + weights * np.log1p(step * delta / local)
                ).sum(1)
                reject = (
                    gain + 1e-13 * (1 + counts.sum(1)) < 0.0001 * step[:, 0] * expected
                )
                if not reject.any():
                    break
                step[reject] *= 0.5
            else:
                raise ArithmeticError("Simplex line search failed")
            local += step * delta
        else:
            raise ArithmeticError("Three-frame MAP did not converge")
        ans[ids] = local
    return ans.reshape(shape)


def posterior(k, exposure, B, mu, prior, kappa, n0):
    """Return posterior density, frame shares, and floor-subtracted frame activity."""
    k = np.asarray(k, float)
    E = np.asarray(exposure, float)
    mu = np.asarray(mu, float)
    if (
        (E < 0).any()
        or (mu <= 0).any()
        or kappa <= 0
        or not np.isfinite(E + mu + kappa).all()
    ):
        raise ValueError("Invalid rate or exposure")
    if np.any((E == 0) & (k.sum(-1) > 0)):
        raise ValueError("Observed mass on an empty window")
    rate = (k.sum(-1) + kappa * mu) / (E + kappa)
    alpha = frame_map(k, B, prior, n0)
    return rate, alpha, rate[..., None] * (alpha - alpha.min(-1, keepdims=True))
