import numpy as np
import pandas as pd

TRADING_DAYS = 252


def _rets(values: pd.Series) -> pd.Series:
    return values.pct_change().dropna()


def _daily_rf(rf, index: pd.Index) -> pd.Series:
    """
    Convert rf (float or annual Series) to a daily Series aligned to index.
    - float: broadcast as constant daily rate (annual / 252)
    - Series: assumed annual, reindexed + ffilled, then divided by 252
    """
    if isinstance(rf, pd.Series):
        return rf.reindex(index, method="ffill").ffill().bfill() / TRADING_DAYS
    return pd.Series(rf / TRADING_DAYS, index=index)


def _excess_rets(values: pd.Series, rf) -> pd.Series:
    """Daily portfolio returns minus the daily risk-free rate."""
    rets = _rets(values)
    return rets - _daily_rf(rf, rets.index)


def total_return(values: pd.Series) -> float:
    return float(values.iloc[-1] / values.iloc[0] - 1)


def annualized_return(values: pd.Series) -> float:
    n_years = len(values) / TRADING_DAYS
    if n_years <= 0:
        return 0.0
    return float((1 + total_return(values)) ** (1 / n_years) - 1)


def annualized_volatility(values: pd.Series) -> float:
    return float(_rets(values).std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(values: pd.Series, rf=0.05) -> float:
    """
    Sharpe ratio. rf can be a float (annualised constant) or a pd.Series
    (daily annualised yield — e.g. from fetch_treasury_yield).
    """
    excess = _excess_rets(values, rf)
    vol = annualized_volatility(values)
    if vol <= 0:
        return 0.0
    return float(excess.mean() * TRADING_DAYS / vol)


def sortino_ratio(values: pd.Series, rf=0.05) -> float:
    """Sortino ratio using time-varying or fixed rf."""
    excess = _excess_rets(values, rf)
    downside = float(excess[excess < 0].std() * np.sqrt(TRADING_DAYS))
    ann_excess = float(excess.mean() * TRADING_DAYS)
    return float(ann_excess / downside) if downside > 0 else 0.0


def max_drawdown(values: pd.Series) -> float:
    return float((values / values.cummax() - 1).min())


def drawdown_series(values: pd.Series) -> pd.Series:
    return values / values.cummax() - 1


def calmar_ratio(values: pd.Series) -> float:
    ann_ret = annualized_return(values)
    mdd = abs(max_drawdown(values))
    return float(ann_ret / mdd) if mdd > 0 else 0.0


def win_rate(values: pd.Series) -> float:
    return float((_rets(values) > 0).mean())


def beta(portfolio: pd.Series, benchmark: pd.Series) -> float:
    port_r = _rets(portfolio)
    bench_r = _rets(benchmark)
    aligned = pd.concat([port_r, bench_r], axis=1).dropna()
    if len(aligned) < 10:
        return float("nan")
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1]) if cov[1, 1] > 0 else float("nan")


def alpha(portfolio: pd.Series, benchmark: pd.Series, rf=0.05) -> float:
    """Jensen's alpha. rf can be float or Series."""
    b = beta(portfolio, benchmark)
    if np.isnan(b):
        return float("nan")
    # Use mean annualised rf for the alpha formula
    if isinstance(rf, pd.Series):
        rf_ann = float(rf.mean())
    else:
        rf_ann = rf
    port_ret = annualized_return(portfolio)
    bench_ret = annualized_return(benchmark)
    return float(port_ret - (rf_ann + b * (bench_ret - rf_ann)))


def rolling_sharpe(values: pd.Series, window: int = TRADING_DAYS, rf=0.05) -> pd.Series:
    """Rolling Sharpe. rf can be float or Series."""
    rets = _rets(values)
    excess = rets - _daily_rf(rf, rets.index)
    roll_mean = excess.rolling(window).mean()
    roll_std = rets.rolling(window).std()
    rs = roll_mean / roll_std * np.sqrt(TRADING_DAYS)
    return rs.rename("Rolling Sharpe")


def return_attribution(weights: pd.Series, asset_values: dict) -> pd.DataFrame:
    """Each column = weight_i * cumulative_return_i. Columns sum to portfolio cumulative return."""
    tickers = weights.index.tolist()
    return pd.DataFrame({t: weights[t] * (asset_values[t] - 1) for t in tickers})


def risk_attribution(weights: pd.Series, returns: pd.DataFrame) -> pd.DataFrame:
    """Component risk contribution. Returns Variance % and Vol Contrib % per asset."""
    tickers = weights.index.tolist()
    w = weights[tickers].values
    cov = returns[tickers].cov().values
    port_var = float(w @ cov @ w)
    if port_var <= 0:
        eq = np.ones(len(tickers)) / len(tickers)
        return pd.DataFrame({"Variance %": eq * 100, "Vol Contrib %": eq * 100}, index=tickers)
    component_var = w * (cov @ w)
    port_vol = np.sqrt(port_var)
    return pd.DataFrame(
        {
            "Variance %": component_var / port_var * 100,
            "Vol Contrib %": (component_var / port_vol) / port_vol * 100,
        },
        index=tickers,
    )


def compute_metrics(
    values: pd.Series, benchmark: pd.Series = None, rf=0.05
) -> dict:
    m = {
        "Total Return": total_return(values),
        "Annualized Return": annualized_return(values),
        "Volatility (Ann.)": annualized_volatility(values),
        "Sharpe Ratio": sharpe_ratio(values, rf),
        "Sortino Ratio": sortino_ratio(values, rf),
        "Max Drawdown": max_drawdown(values),
        "Calmar Ratio": calmar_ratio(values),
        "Win Rate": win_rate(values),
    }
    if benchmark is not None:
        m["Beta"] = beta(values, benchmark)
        m["Alpha (Ann.)"] = alpha(values, benchmark, rf)
    return m
