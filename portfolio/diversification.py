import numpy as np
import pandas as pd
import yfinance as yf
from concurrent.futures import ThreadPoolExecutor


def hhi(weights: pd.Series) -> float:
    """Herfindahl-Hirschman Index. 1/n = perfectly equal, 1 = fully concentrated."""
    return float((weights ** 2).sum())


def effective_n(weights: pd.Series) -> float:
    """Effective number of assets (1/HHI). Equals n only when perfectly equal-weighted."""
    h = hhi(weights)
    return 1.0 / h if h > 0 else float(len(weights))


def normalized_hhi(weights: pd.Series) -> float:
    """HHI scaled to [0, 1]: 0 = perfectly equal, 1 = all in one asset."""
    n = len(weights)
    if n <= 1:
        return 1.0
    h = hhi(weights)
    return (h - 1 / n) / (1 - 1 / n)


def fetch_ticker_meta(tickers: list) -> pd.DataFrame:
    """Fetch sector, industry, and country for each ticker from yfinance in parallel."""
    def _one(t):
        try:
            info = yf.Ticker(t).info
            return {
                "ticker": t,
                "sector":   info.get("sector",   "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "country":  info.get("country",  "United States"),
            }
        except Exception:
            return {"ticker": t, "sector": "Unknown", "industry": "Unknown", "country": "Unknown"}

    with ThreadPoolExecutor(max_workers=10) as ex:
        rows = list(ex.map(_one, tickers))
    return pd.DataFrame(rows).set_index("ticker")


def group_weights(weights: pd.Series, groups: pd.Series) -> pd.Series:
    """Sum portfolio weights by group label (sector / country)."""
    df = pd.DataFrame({"weight": weights, "group": groups})
    return df.groupby("group")["weight"].sum().sort_values(ascending=False)


def _group_hhi_norm(group_w: pd.Series) -> float:
    """Normalised HHI for a group weight Series (0 = spread, 1 = all in one group)."""
    n = len(group_w)
    if n <= 1:
        return 1.0
    h = float((group_w ** 2).sum())
    return (h - 1 / n) / (1 - 1 / n)


def avg_pairwise_correlation(returns: pd.DataFrame) -> float:
    """Mean of upper triangle of the correlation matrix (pairwise, no diagonal)."""
    if returns.shape[1] < 2:
        return 0.0
    corr = returns.corr().values
    n = corr.shape[0]
    upper = corr[np.triu_indices(n, k=1)]
    return float(upper.mean())


def cluster_order(returns: pd.DataFrame) -> list:
    """Return column order from hierarchical clustering of the correlation matrix."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform

    corr = returns.corr()
    dist = 1 - corr.abs()
    np.fill_diagonal(dist.values, 0)
    dist_condensed = squareform(dist.values, checks=False)
    dist_condensed = np.clip(dist_condensed, 0, None)
    Z = linkage(dist_condensed, method="ward")
    order = leaves_list(Z)
    return [returns.columns[i] for i in order]


def diversification_score(
    weights: pd.Series,
    returns: pd.DataFrame,
    meta: pd.DataFrame,
) -> dict:
    """
    Composite diversification score 0–100.

    Components and their maximum points:
      Weight Concentration     25  (normalised HHI of holdings)
      Sector Diversification   25  (normalised HHI of sector weights)
      Geographic Diversification 20 (normalised HHI of country weights)
      Correlation              20  (1 − avg pairwise correlation, floored at 0)
      Effective Assets         10  (effective_n / n)
    """
    tickers = weights.index.tolist()
    n = len(tickers)

    # 1. Weight concentration
    norm_w = normalized_hhi(weights)
    weight_score = 25.0 * (1.0 - norm_w)

    # 2. Sector
    sectors = meta.reindex(tickers)["sector"].fillna("Unknown")
    sector_w = group_weights(weights, sectors)
    norm_s = _group_hhi_norm(sector_w)
    sector_score = 25.0 * (1.0 - norm_s)

    # 3. Geographic
    countries = meta.reindex(tickers)["country"].fillna("Unknown")
    country_w = group_weights(weights, countries)
    norm_g = _group_hhi_norm(country_w)
    country_score = 20.0 * (1.0 - norm_g)

    # 4. Correlation (clamp avg_corr to [0, 1] so negatively correlated assets score full marks)
    avg_corr = avg_pairwise_correlation(returns[tickers])
    corr_score = 20.0 * (1.0 - max(0.0, avg_corr))

    # 5. Effective assets
    eff = effective_n(weights)
    eff_score = 10.0 * min(1.0, eff / n)

    total = weight_score + sector_score + country_score + corr_score + eff_score

    return {
        "total": round(total, 1),
        "components": {
            "Weight Concentration":      round(weight_score, 1),
            "Sector Diversification":    round(sector_score, 1),
            "Geographic Diversification": round(country_score, 1),
            "Correlation":               round(corr_score, 1),
            "Effective Assets":          round(eff_score, 1),
        },
        "max_components": {
            "Weight Concentration":      25,
            "Sector Diversification":    25,
            "Geographic Diversification": 20,
            "Correlation":               20,
            "Effective Assets":          10,
        },
        "hhi":             hhi(weights),
        "normalized_hhi":  norm_w,
        "effective_n":     eff,
        "n_sectors":       len(sector_w),
        "n_countries":     len(country_w),
        "sector_weights":  sector_w,
        "country_weights": country_w,
        "avg_correlation": avg_corr,
    }
