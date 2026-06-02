import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize

from portfolio.fundamentals import fetch_fundamentals, compute_mktcap_weights

REBAL_PERIODS = {
    "Buy & Hold": None,
    "Monthly": "ME",
    "Quarterly": "QE",
    "Semi-Annual": "6ME",
    "Annual": "YE",
}

WEIGHTING_STRATEGIES = [
    "Equal Weight",
    "Market Cap Weight",
    "Risk Parity",
    "Min Variance",
    "Max Sharpe",
    "Custom",
]

WEIGHTING_DESCRIPTIONS = {
    "Equal Weight": "Same allocation to every stock — simple and fully diversified.",
    "Market Cap Weight": "Larger companies receive bigger allocations, like an index fund.",
    "Risk Parity": "Each stock contributes equally to portfolio risk (inverse-volatility weighting).",
    "Min Variance": "Minimises total portfolio variance via mean-variance optimisation.",
    "Max Sharpe": "Maximises the Sharpe ratio — best risk-adjusted return historically.",
    "Custom": "You specify the exact weight for each ticker.",
}

BENCHMARKS = {
    "SPY (S&P 500)": "SPY",
    "QQQ (NASDAQ-100)": "QQQ",
    "IWM (Russell 2000)": "IWM",
    "AGG (US Bonds)": "AGG",
    "GLD (Gold)": "GLD",
    "None": None,
    "Custom": "__custom__",
}


def fetch_prices(tickers: list, start: str, end: str) -> pd.DataFrame:
    if not tickers:
        return pd.DataFrame()
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices.columns = [str(c) for c in prices.columns]
    return prices.dropna(how="all")


TREASURY_TENORS = {
    "3M T-Bill":   "^IRX",
    "5Y Treasury":  "^FVX",
    "10Y Treasury": "^TNX",
    "30Y Treasury": "^TYX",
}


def fetch_treasury_yield(tenor_ticker: str, start: str, end: str) -> pd.Series:
    """
    Download the US Treasury yield series for a given ticker (e.g. '^IRX').
    Returns a daily series in decimal form (5% → 0.05), forward-filled for holidays.
    """
    raw = yf.download(tenor_ticker, start=start, end=end, progress=False, auto_adjust=True)
    if raw.empty:
        return pd.Series(dtype=float)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return (close / 100).ffill()


def build_rf_series(
    yield_series: pd.Series,
    price_index: pd.DatetimeIndex,
    rebal_period: str = None,
) -> pd.Series:
    """
    Create a stepped daily risk-free rate series aligned to price_index.
    The yield is sampled at each rebalancing date and held constant until the next one.
    Falls back to simple ffill if no rebalancing (buy-and-hold).
    """
    rf = yield_series.reindex(price_index, method="ffill").ffill().bfill()

    if rebal_period is not None:
        rebal_idx = set(pd.DatetimeIndex(price_index).to_series().resample(rebal_period).last())
        stepped = rf.copy()
        last_val = float(rf.iloc[0]) if not rf.empty else 0.05
        for dt in price_index:
            if dt in rebal_idx:
                last_val = float(rf.get(dt, last_val))
            stepped[dt] = last_val
        return stepped

    return rf


def compute_target_weights(
    strategy: str,
    tickers: list,
    returns: pd.DataFrame,
    custom_weights: list = None,
) -> pd.Series:
    n = len(tickers)
    equal = np.ones(n) / n

    if strategy == "Equal Weight":
        w = equal

    elif strategy == "Custom":
        if not custom_weights or len(custom_weights) < n:
            w = equal
        else:
            w = np.array(custom_weights[:n], dtype=float)
            total = w.sum()
            w = w / total if total > 0 else equal

    elif strategy == "Risk Parity":
        vols = returns[tickers].std().replace(0, np.nan)
        inv_vol = (1.0 / vols).fillna(0)
        total = inv_vol.sum()
        w = (inv_vol / total).values if total > 0 else equal

    elif strategy == "Min Variance":
        cov = returns[tickers].cov().values
        def portfolio_var(weights):
            return weights @ cov @ weights
        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        bounds = [(0.0, 1.0)] * n
        res = minimize(
            portfolio_var, equal, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 1000},
        )
        w = res.x if res.success else equal

    elif strategy == "Max Sharpe":
        mean_rets = returns[tickers].mean().values * 252
        cov = returns[tickers].cov().values * 252
        def neg_sharpe(weights):
            ret = weights @ mean_rets
            vol = np.sqrt(weights @ cov @ weights)
            return -(ret / vol) if vol > 1e-8 else 0.0
        constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
        bounds = [(0.0, 1.0)] * n
        res = minimize(
            neg_sharpe, equal, method="SLSQP",
            bounds=bounds, constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 1000},
        )
        w = res.x if res.success else equal

    elif strategy == "Market Cap Weight":
        fund = fetch_fundamentals(tickers)
        weights_series = compute_mktcap_weights(tickers, fund)
        w = weights_series.reindex(tickers).fillna(0).values

    else:
        w = equal

    # Ensure non-negative and normalised
    w = np.clip(w, 0, None)
    total = w.sum()
    w = w / total if total > 0 else equal

    return pd.Series(w, index=tickers)


def simulate_portfolio(
    prices: pd.DataFrame,
    target_weights: pd.Series,
    rebal_period: str = None,
) -> pd.Series:
    tickers = target_weights.index.tolist()
    prices = prices[tickers]
    daily_rets = prices.pct_change()

    rebal_dates: set = set()
    if rebal_period is not None:
        rebal_dates = set(prices.resample(rebal_period).last().index)

    current_weights = target_weights.copy()
    values = np.zeros(len(prices))
    values[0] = 1.0

    for i in range(1, len(prices)):
        date = prices.index[i]
        day_ret = daily_rets.iloc[i]

        port_ret = (day_ret * current_weights).sum()
        values[i] = values[i - 1] * (1 + port_ret)

        asset_vals = current_weights * (1 + day_ret)
        total = asset_vals.sum()
        current_weights = asset_vals / total if total > 0 else current_weights

        if date in rebal_dates:
            current_weights = target_weights.copy()

    return pd.Series(values, index=prices.index, name="Portfolio")
