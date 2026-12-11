"""Strategy"""

from math import isclose

from fractal.strategies.hyperliquid_basis import HyperliquidBasis

from risk import bands


class AdaptiveBasis(HyperliquidBasis):

    def configure(self, prices, sigmas):
        self._schedule = iter(zip(prices, sigmas, strict=True))
        self.threshold_log = []

    def predict(self):
        expected_price, sigma = next(self._schedule)
        spot = self.get_entity('SPOT')
        hedge = self.get_entity('HEDGE')
        if not isclose(spot.global_state.price, expected_price, rel_tol=1e-10):
            raise RuntimeError('Observation alignment failed')

        equity = spot.balance + hedge.balance
        
        if not self.threshold_log and equity == 0:
            equity = self._params.INITIAL_BALANCE
        lower, target, upper = bands(sigma, equity)

        # L = (1 - alpha) / alpha
        self._params.MIN_LEVERAGE = 1 / upper - 1
        self._params.TARGET_LEVERAGE = 1 / target - 1
        self._params.MAX_LEVERAGE = 1 / lower - 1
        self.threshold_log.append((sigma, lower, target, upper))

        return super().predict()
