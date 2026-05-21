import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
import yfinance as yf

_FIELDS = ["marketCap", "trailingPE", "earningsGrowth", "revenueGrowth", "beta"]


def _fetch_one(ticker: str) -> tuple:
    try:
        info = yf.Ticker(ticker).info
        return ticker, {f: info.get(f) for f in _FIELDS}
    except Exception:
        return ticker, {f: None for f in _FIELDS}


def fetch_fundamentals(tickers: list) -> pd.DataFrame:
    results = {}
    with ThreadPoolExecutor(max_workers=min(len(tickers), 8)) as pool:
        futures = {pool.submit(_fetch_one, t): t for t in tickers}
        for future in as_completed(futures):
            ticker, data = future.result()
            results[ticker] = data
    df = pd.DataFrame(results, index=_FIELDS).T
    df = df.apply(pd.to_numeric, errors="coerce")
    return df.reindex(tickers)


def compute_mktcap_weights(tickers: list, fundamentals: pd.DataFrame) -> pd.Series:
    caps = fundamentals.loc[tickers, "marketCap"].fillna(0).clip(lower=0)
    total = caps.sum()
    if total == 0:
        return pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
    return caps / total


def compute_value_weights(tickers: list, fundamentals: pd.DataFrame) -> pd.Series:
    pe = fundamentals.loc[tickers, "trailingPE"].copy()
    pe = pe[pe > 0].dropna()
    if pe.empty:
        return pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
    inv_pe = 1.0 / pe
    inv_pe = inv_pe.reindex(tickers).fillna(0)
    total = inv_pe.sum()
    return inv_pe / total if total > 0 else pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)


def compute_growth_weights(
    tickers: list, fundamentals: pd.DataFrame, returns: pd.DataFrame
) -> pd.Series:
    growth = fundamentals.loc[tickers, "earningsGrowth"].copy()
    # Fill missing with revenueGrowth as proxy
    rev = fundamentals.loc[tickers, "revenueGrowth"]
    growth = growth.combine_first(rev)

    valid = growth.dropna()
    if valid.empty or (valid <= 0).all():
        # Fallback: 3-month momentum
        lookback = min(63, len(returns))
        mom = returns.iloc[-lookback:][tickers].mean()
        mom = mom.clip(lower=0)
        total = mom.sum()
        if total == 0:
            return pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
        return mom / total

    growth = growth.reindex(tickers).fillna(0).clip(lower=0)
    total = growth.sum()
    if total == 0:
        return pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
    return growth / total


def compute_defensive_weights(tickers: list, returns: pd.DataFrame) -> pd.Series:
    # Compute beta of each asset vs equal-weighted portfolio as market proxy
    market = returns[tickers].mean(axis=1)
    betas = pd.Series(index=tickers, dtype=float)
    for t in tickers:
        asset_rets = returns[t].dropna()
        mkt = market.reindex(asset_rets.index)
        aligned = pd.concat([asset_rets, mkt], axis=1).dropna()
        if len(aligned) < 30:
            betas[t] = 1.0
            continue
        cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
        betas[t] = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 1.0

    # Weight inversely proportional to beta; floor beta at 0.1 to avoid blow-up
    inv_beta = 1.0 / betas.clip(lower=0.1)
    total = inv_beta.sum()
    return inv_beta / total if total > 0 else pd.Series(np.ones(len(tickers)) / len(tickers), index=tickers)
