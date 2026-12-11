from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


def load_market(path):
    market = pd.read_csv(path, parse_dates=['timestamp'])
    market = market.sort_values('timestamp').reset_index(drop=True)
    if not market.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError('Expected consecutive hourly observations')
    if not market[['SPOT_price', 'HEDGE_funding_rate']].notna().all().all():
        raise ValueError('Missing market inputs')
    return market


def download_market(path):
    from fractal.loaders.base_loader import LoaderType
    from fractal.loaders.binance import BinanceFundingLoader, BinancePriceLoader

    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    end = datetime(2025, 5, 1, tzinfo=timezone.utc)
    prices = BinancePriceLoader(
        'LINKUSDT', interval='1h', loader_type=LoaderType.CSV,
        start_time=start, end_time=end + timedelta(hours=1),
    ).read(with_run=True)
    rates = BinanceFundingLoader(
        ticker='LINKUSDT', start_time=start, end_time=end,
    ).read(with_run=True)

    market = prices.join(rates).sort_index().loc[start:end]

    market['rate'] = market['rate'].fillna(0)
    market = market.dropna().rename(columns={
        'price': 'SPOT_price', 'rate': 'HEDGE_funding_rate',
    })
    expected = pd.date_range(start, end, freq='h')
    if not market.index.equals(expected):
        raise ValueError('Downloaded prices do not cover the expected complete hourly window')
    if rates.empty:
        raise ValueError('No funding observations returned')

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    market.rename_axis('timestamp').reset_index().to_csv(path, index=False)
