import numpy as np
import pandas as pd

HOURS_YEAR = 365 * 24


def volatility_paths(prices, train_hours=180 * 24, half_life_hours=7 * 24,
                     stress=1.5):
    """EWMA без look-ahead: на шаге t используются цены до t включительно."""
    prices = np.asarray(prices, dtype=float)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError('Prices must be finite and positive')
    if not 2 <= train_hours < len(prices) - 1 or half_life_hours <= 0 or stress <= 0:
        raise ValueError('Invalid calibration settings')

    returns = np.diff(np.log(prices))
    variance = float(np.mean(returns[:train_hours] ** 2))
    decay = 2 ** (-1 / half_life_hours)
    sigmas = []
    for t in range(train_hours, len(prices)):
        if t > train_hours:
            variance = decay * variance + (1 - decay) * returns[t - 1] ** 2
        sigmas.append(stress * np.sqrt(HOURS_YEAR * variance))

    return pd.DataFrame({'sigma_ewma': sigmas},
                        index=np.arange(train_hours, len(prices)))
