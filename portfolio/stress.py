import numpy as np
import pandas as pd

from portfolio.constructor import fetch_prices, simulate_portfolio

HISTORICAL_SCENARIOS = {
    "2008 Financial Crisis": {
        "start": "2008-09-01",
        "end": "2009-03-09",
        "description": "Lehman Brothers collapse triggers global meltdown. S&P 500 fell ~52%.",
        "color": "#DC2626",
    },
    "COVID-19 Crash": {
        "start": "2020-02-20",
        "end": "2020-03-23",
        "description": "Fastest bear market in history. S&P 500 fell ~34% in 33 days.",
        "color": "#7C3AED",
    },
    "Dot-com Bust": {
        "start": "2000-03-24",
        "end": "2002-10-09",
        "description": "Tech bubble burst. NASDAQ fell ~78%, S&P 500 ~49% over 2.5 years.",
        "color": "#B45309",
    },
    "2022 Rate Hike Selloff": {
        "start": "2022-01-03",
        "end": "2022-10-12",
        "description": "Fed's aggressive hiking cycle. S&P 500 fell ~25%, NASDAQ ~35%.",
        "color": "#0891B2",
    },
    "2011 European Debt Crisis": {
        "start": "2011-04-29",
        "end": "2011-10-03",
        "description": "Euro-zone sovereign debt fears. S&P 500 fell ~19%.",
        "color": "#059669",
    },
    "2018 Q4 Selloff": {
        "start": "2018-10-03",
        "end": "2018-12-24",
        "description": "Trade war + Fed tightening. S&P 500 fell ~20% in three months.",
        "color": "#DB2777",
    },
}


def run_historical_scenario(
    tickers: list,
    weights: pd.Series,
    start: str,
    end: str,
    benchmark_ticker: str = None,
) -> dict | None:
    """
    Simulate portfolio through a historical crisis period.
    Tickers that don't have data for the period are dropped and weights redistributed.
    """
    all_fetch = list(tickers)
    if benchmark_ticker:
        all_fetch.append(benchmark_ticker)

    prices_raw = fetch_prices(all_fetch, start, end)
    if prices_raw.empty:
        return None

    # Keep only tickers with enough data
    avail = [
        t for t in tickers
        if t in prices_raw.columns and prices_raw[t].notna().sum() > 5
    ]
    if not avail:
        return None

    missing = [t for t in tickers if t not in avail]

    # Redistribute weights to available tickers
    avail_w = weights[avail]
    avail_w = avail_w / avail_w.sum()

    prices = prices_raw[avail].ffill().bfill().dropna(axis=1, how="all")
    if prices.empty or len(prices) < 3:
        return None

    portfolio = simulate_portfolio(prices, avail_w, None)  # no rebalancing during scenario

    bench = None
    if benchmark_ticker and benchmark_ticker in prices_raw.columns:
        bs = prices_raw[benchmark_ticker].ffill().bfill().dropna()
        if not bs.empty:
            bench = bs / bs.iloc[0]
            bench.name = benchmark_ticker

    # Metrics
    total_loss = float(portfolio.iloc[-1] / portfolio.iloc[0] - 1)
    max_dd = float((portfolio / portfolio.cummax() - 1).min())
    daily_rets = portfolio.pct_change().dropna()
    worst_day = float(daily_rets.min())
    duration_days = len(portfolio)

    return {
        "portfolio": portfolio / portfolio.iloc[0],  # normalise to 1.0
        "benchmark": bench,
        "total_loss": total_loss,
        "max_drawdown": max_dd,
        "worst_day": worst_day,
        "duration_days": duration_days,
        "available_tickers": avail,
        "missing_tickers": missing,
    }


def apply_uniform_shock(weights: pd.Series, shock_pct: float) -> dict:
    """Apply a single % shock uniformly to all holdings."""
    portfolio_impact = shock_pct  # uniform shock: weighted sum = shock
    asset_impacts = {t: shock_pct for t in weights.index}
    asset_contributions = {t: weights[t] * shock_pct for t in weights.index}
    return {
        "portfolio_impact": portfolio_impact,
        "asset_impacts": asset_impacts,
        "asset_contributions": asset_contributions,
    }


def apply_custom_shock(weights: pd.Series, shocks: dict) -> dict:
    """Apply per-asset % shocks. Missing tickers default to 0."""
    asset_impacts = {t: shocks.get(t, 0.0) for t in weights.index}
    asset_contributions = {t: weights[t] * asset_impacts[t] for t in weights.index}
    portfolio_impact = sum(asset_contributions.values())
    return {
        "portfolio_impact": portfolio_impact,
        "asset_impacts": asset_impacts,
        "asset_contributions": asset_contributions,
    }


def volatility_sensitivity(
    weights: pd.Series,
    returns: pd.DataFrame,
    rf: float = 0.05,
    n_points: int = 30,
) -> pd.DataFrame:
    """
    Vary portfolio volatility by scaling the covariance matrix.
    Returns metrics at each scale factor from 0.4x to 2.5x historical vol.
    """
    tickers = weights.index.tolist()
    w = weights[tickers].values
    ann_ret = returns[tickers].mean().values * 252
    cov_hist = returns[tickers].cov().values * 252
    base_port_ret = float(w @ ann_ret)

    scales = np.linspace(0.4, 2.5, n_points)
    rows = []
    for s in scales:
        cov_s = cov_hist * s ** 2
        port_vol = float(np.sqrt(w @ cov_s @ w))
        sharpe = (base_port_ret - rf) / port_vol if port_vol > 0 else 0.0
        # Approximate expected max drawdown: E[MDD] ≈ vol * sqrt(T) for Brownian motion
        est_mdd = -port_vol * np.sqrt(1)  # 1 year horizon
        rows.append({
            "Vol Scale": round(s, 3),
            "Portfolio Vol (Ann.)": port_vol,
            "Sharpe Ratio": sharpe,
            "Est. Max Drawdown": est_mdd,
        })
    return pd.DataFrame(rows)


def correlation_sensitivity(
    weights: pd.Series,
    returns: pd.DataFrame,
    n_points: int = 30,
) -> pd.DataFrame:
    """
    Blend from historical correlation (0) toward perfect correlation (1).
    Shows how portfolio vol rises as assets become more correlated.
    """
    tickers = weights.index.tolist()
    w = weights[tickers].values
    cov_hist = returns[tickers].cov().values * 252
    vols = np.sqrt(np.diag(cov_hist))
    perfect_cov = np.outer(vols, vols)  # all correlations = 1

    blends = np.linspace(0, 1, n_points)
    rows = []
    for b in blends:
        cov_b = (1 - b) * cov_hist + b * perfect_cov
        port_vol = float(np.sqrt(w @ cov_b @ w))
        rows.append({
            "Correlation Intensity": round(b, 3),
            "Portfolio Vol (Ann.)": port_vol,
        })
    return pd.DataFrame(rows)
