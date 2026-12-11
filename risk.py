"""Analytical model of liquidation risk"""

from functools import lru_cache
from math import exp, log1p, sqrt

from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr


def liquidation_probability(alpha, sigma, mu, h, theta):
    if not (0 <= alpha <= 1 and sigma >= 0 and h > 0 and theta >= 0):
        raise ValueError('Invalid risk inputs')
    if alpha == 1:
        return 0.0

    # z = 1 / ((1 + theta) * (1 - alpha)).
    barrier = -log1p(theta) - log1p(-alpha)
    if barrier <= 0:
        return 1.0
    if sigma == 0:
        return float(mu * h >= barrier)

    drift = mu - sigma * sigma / 2
    scale = sigma * sqrt(h)

    probability = ndtr((drift * h - barrier) / scale) + exp(
        2 * drift * barrier / sigma**2 + log_ndtr((-drift * h - barrier) / scale)
    )
    return min(1.0, max(0.0, float(probability)))


@lru_cache(maxsize=32768)
def optimal_collateral(sigma, mu, h, theta, epsilon):
    """Infinum alpha"""
    if not 0 < epsilon < 1:
        raise ValueError('Invalid epsilon')
    if sigma == 0:
        return min(1.0, 1 - exp(-max(0, mu * h)) / (1 + theta))
    return brentq(
        lambda alpha: liquidation_probability(alpha, sigma, mu, h, theta) - epsilon,
        theta / (1 + theta), 1.0, xtol=1e-12,
    )


def bands(sigma, equity, theta=0.05, mu=0.0):
    lower = max(1 / 9, optimal_collateral(sigma, mu, 3 / 8760, theta, 1e-4))
    target = max(1 / 7, lower + 0.01,
                 optimal_collateral(sigma, mu, 24 / 8760, theta, 1e-3))
    if target >= 1 or equity <= 0:
        raise ValueError('Infeasible controller state')
    upper = min(1.0, max(0.5, target + 0.01))
    return lower, target, upper
