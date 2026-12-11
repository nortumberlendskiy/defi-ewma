"""Saved backtest graphs"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

INITIAL_BALANCE = 1_000_000
GRID_METRICS = {
    'net_return_pct': 'Net return (%)',
    'fractal_sharpe': 'Sharpe ratio',
    'fractal_fees_paid': 'Fees (USD)',
    'max_drawdown_including_entry_pct': 'Maximum drawdown (%)',
    'mean_collateral_pct': 'Mean collateral (%)',
    'position_changes': 'Position changes',
}
PORTFOLIO_METRICS = {
    'equity': 'Portfolio equity (USD)', 'drawdown': 'Drawdown (%)',
    'collateral': 'Collateral share (%)', 'leverage': 'Short leverage (x)',
}
RISK_METRICS = {
    'sigma': 'Annualized stressed volatility (%)',
    'alpha_target': 'Target collateral (%)',
    'alpha_lower': 'Lower collateral threshold (%)',
    'alpha_upper': 'Upper collateral threshold (%)',
}
COMPARISON_METRICS = {
    'final_equity': 'Final equity (USD)', 'net_pnl': 'Net profit (USD)',
    'fractal_sharpe': 'Sharpe ratio', 'fractal_fees_paid': 'Fees (USD)',
}


def read_series(path):
    return pd.read_csv(path, parse_dates=['timestamp']).set_index('timestamp')


def portfolio_series(frame):
    equity = frame.net_balance
    return pd.DataFrame({
        'equity': equity,
        'drawdown': 100 * (equity / equity.cummax().clip(lower=INITIAL_BALANCE) - 1),
        'collateral': 100 * frame.HEDGE_balance / equity,
        'leverage': (frame.HEDGE_positions_0_amount.abs() * frame.HEDGE_mark_price
                     / frame.HEDGE_balance.where(frame.HEDGE_balance > 0)),
    })


def save_plot(out, name, ylabel, xlabel=None):
    plt.ylabel(ylabel)
    if xlabel:
        plt.xlabel(xlabel)
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(out / f'{name}.png', dpi=160)
    plt.close()


def plot_series(out, series, metrics, prefix=''):
    for key, label in metrics.items():
        plt.figure(figsize=(12, 5))
        for name, frame in series.items():
            baseline = name == 'Original'
            plt.plot(frame.index, frame[key], label=name,
                     linewidth=2 if baseline else 0.9,
                     linestyle='--' if baseline else '-')
        plt.legend(ncol=4)
        save_plot(out, prefix + key, label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default='results/grid')
    parser.add_argument('--out', default='results/plots')
    args = parser.parse_args()
    root, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(root / 'summary.csv').sort_values('half_life_days')

    original = portfolio_series(read_series(root / 'original' / 'LINK.csv'))
    portfolios, risks = {}, {}
    for row in summary.itertuples():
        label = f'EWMA {row.half_life_days:g}d'
        folder = root / row.strategy
        portfolios[label] = portfolio_series(read_series(folder / 'LINK.csv'))
        risks[label] = 100 * read_series(folder / 'thresholds.csv')
        if not portfolios[label].index.equals(original.index):
            raise ValueError('Comparison timestamps differ')

    for key, label in GRID_METRICS.items():
        plt.figure(figsize=(8, 4))
        plt.plot(summary.half_life_days, summary[key], marker='o')
        plt.xticks(summary.half_life_days, rotation=35)
        save_plot(out, key, label, 'EWMA half-life (days)')

    plot_series(out, portfolios, PORTFOLIO_METRICS)
    plot_series(out, risks, RISK_METRICS)
    plot_series(out, {'Original': original, **portfolios},
                {key: PORTFOLIO_METRICS[key] for key in ('equity', 'drawdown')},
                prefix='comparison_')

    baseline = pd.read_csv(root / 'original' / 'summary.csv')
    combined = pd.concat([baseline, summary], ignore_index=True)
    for key, label in COMPARISON_METRICS.items():
        plt.figure(figsize=(10, 4))
        plt.bar(combined.strategy, combined[key])
        plt.xticks(rotation=35)
        save_plot(out, 'comparison_' + key, label)
    combined.to_csv(out / 'comparison.csv', index=False)
    print(f'Plots saved to {out}')


if __name__ == '__main__':
    main()
