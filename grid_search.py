import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from fractal.core.base import Observation
from fractal.core.entities import HyperliquidGlobalState, UniswapV3LPGlobalState
from fractal.strategies.hyperliquid_basis import HyperliquidBasis, HyperliquidBasisParams

from market import download_market, load_market
from strategy import AdaptiveBasis
from volatility import volatility_paths

INITIAL_BALANCE = 1_000_000
EXECUTION_COST = 0.005
TRAIN_HOURS = 180 * 24
STRESS = 1.5
HALF_LIVES = [1, 3, 7, 14, 30, 60, 90]


def make_observations(market):
    columns = ['timestamp', 'SPOT_price', 'HEDGE_funding_rate']
    return [
        Observation(timestamp=time, states={
            'SPOT': UniswapV3LPGlobalState(
                price=price, tvl=0, volume=0, fees=0, liquidity=0,
            ),
            'HEDGE': HyperliquidGlobalState(mark_price=price, funding_rate=rate),
        })
        for time, price, rate in market[columns].itertuples(index=False, name=None)
    ]


def summarize(frame, metrics, market, name, half_life):
    """Метрики"""
    equity = frame.net_balance
    amounts = frame.SPOT_amount.to_numpy()
    duration = market.timestamp.iloc[-1] - market.timestamp.iloc[0]
    years = duration.total_seconds() / (365 * 86400)
    growth = equity.iloc[-1] / INITIAL_BALANCE
    peak = equity.cummax().clip(lower=INITIAL_BALANCE)
    changes = ~np.isclose(amounts[1:], amounts[:-1], rtol=1e-10, atol=1e-10)
    row = dict(
        strategy=name,
        half_life_days=half_life,
        final_equity=float(equity.iloc[-1]),
        net_pnl=float(equity.iloc[-1] - INITIAL_BALANCE),
        net_return_pct=float(100 * (growth - 1)),
        net_cagr_pct=float(100 * (growth ** (1 / years) - 1)),
        max_drawdown_including_entry_pct=float(-100 * (equity / peak - 1).min()),
        position_changes=int(changes.sum()),
        mean_collateral_pct=float(100 * (frame.HEDGE_balance / equity).mean()),
    )
    row.update({f'fractal_{key}': float(value) for key, value in asdict(metrics).items()})
    return row


def run(market, sigma, folder, name, half_life):
    """Запуск бэктеста; sigma=None означает Original."""
    folder.mkdir(parents=True, exist_ok=True)
    params = HyperliquidBasisParams(
        MIN_LEVERAGE=1, TARGET_LEVERAGE=3, MAX_LEVERAGE=5,
        INITIAL_BALANCE=INITIAL_BALANCE, EXECUTION_COST=EXECUTION_COST,
    )
    HyperliquidBasis.MAX_LEVERAGE = 10
    AdaptiveBasis.MAX_LEVERAGE = 10
    strategy_class = HyperliquidBasis if sigma is None else AdaptiveBasis
    strategy = strategy_class(debug=False, params=params)
    if sigma is not None:
        strategy.configure(market.SPOT_price, sigma)

    result = strategy.run(make_observations(market))
    frame = result.to_dataframe()
    metrics = result.get_default_metrics()
    frame.to_csv(folder / 'LINK.csv')
    (folder / 'metrics.txt').write_text(str(metrics) + '\n')

    if sigma is not None:
        if len(strategy.threshold_log) != len(market):
            raise RuntimeError('Unexpected predict call count')
        thresholds = pd.DataFrame(strategy.threshold_log, columns=[
            'sigma', 'alpha_lower', 'alpha_target', 'alpha_upper',
        ])
        thresholds['timestamp'] = market.timestamp.to_numpy()
        thresholds.to_csv(folder / 'thresholds.csv', index=False)

    row = summarize(frame, metrics, market, name, half_life)
    print(name, row['final_equity'], flush=True)
    return row


def save_config(out, source, args, data, market):
    config = dict(
        data_source='explicit_csv' if args.market_csv else 'binance_via_fractal',
        data_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest(),
        calibration_start=str(data.timestamp.iloc[0]),
        calibration_end=str(data.timestamp.iloc[TRAIN_HOURS]),
        test_start=str(market.timestamp.iloc[0]),
        test_end=str(market.timestamp.iloc[-1]),
        half_life_days=args.days, stress=STRESS, theta=0.05, mu=0,
        upper_rule='min(1,max(0.5,target+0.01))',
        initial=INITIAL_BALANCE, execution_cost=EXECUTION_COST, research_only=True,
    )
    (out / 'config.json').write_text(json.dumps(config, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market-csv', help='Use local market data instead of downloading')
    parser.add_argument('--cache', default='data/market_LINK.csv', help='Where to save the downloaded data')
    parser.add_argument('--out', default='results/grid')
    parser.add_argument('--days', nargs='+', type=float, default=HALF_LIVES)
    args = parser.parse_args()
    if any(not np.isfinite(d) or d <= 0 for d in args.days) or len(set(args.days)) != len(args.days):
        parser.error('Unique positive half-lives required')

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = args.market_csv or args.cache
    if args.market_csv is None:
        print('Downloading LINKUSDT prices and funding via Fractal...', flush=True)
        download_market(source)
    data = load_market(source)
    if len(data) <= TRAIN_HOURS + 1:
        raise ValueError('Insufficient observations for calibration and backtest')
    
    market = data.iloc[TRAIN_HOURS:]
    save_config(out, source, args, data, market)

    baseline = run(market, None, out / 'original', 'original', None)
    pd.DataFrame([baseline]).to_csv(out / 'original' / 'summary.csv', index=False)
    rows = []
    for days in args.days:
        name = f'ewma_{days:g}d'
        sigma = volatility_paths(data.SPOT_price, TRAIN_HOURS, days * 24, STRESS).sigma_ewma
        rows.append(run(market, sigma, out / name, name, days))
        pd.DataFrame(rows).to_csv(out / 'summary.csv', index=False)

    table = pd.DataFrame(rows).sort_values('final_equity', ascending=False)
    table.to_csv(out / 'summary.csv', index=False)
    print(table[['strategy', 'net_pnl', 'fractal_sharpe',
                 'max_drawdown_including_entry_pct']].to_string(index=False))


if __name__ == '__main__':
    main()
