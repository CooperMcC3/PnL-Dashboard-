import datetime
import os
import signal
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from portfolio.constructor import (
    BENCHMARKS,
    TREASURY_TENORS,
    WEIGHTING_STRATEGIES,
    WEIGHTING_DESCRIPTIONS,
    fetch_prices,
    fetch_treasury_yield,
    build_rf_series,
    compute_target_weights,
    simulate_portfolio,
)
from portfolio.screener import (
    INVESTMENT_STRATEGIES,
    INVESTMENT_DESCRIPTIONS,
    FALLBACK_TICKERS,
    screen_stocks,
)
from portfolio import metrics as m

HORIZONS = {
    "1 Year":   365,
    "3 Years":  3 * 365,
    "5 Years":  5 * 365,
    "10 Years": 10 * 365,
    "Max":      25 * 365,
}

DEFAULT_REBAL = "QE"  # quarterly, not exposed in UI

# ── Helpers ────────────────────────────────────────────────────────────────────
def pct(v: float) -> str:
    return f"{v:.2%}" if v == v else "—"

def num(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}" if v == v else "—"

def _rdylgn(col: pd.Series) -> list:
    mn, mx = col.min(), col.max()
    def _css(v):
        if mn == mx or v != v:
            return ""
        ratio = max(0.0, min(1.0, (v - mn) / (mx - mn)))
        r = int(220 * (1 - ratio))
        g = int(190 * ratio)
        return f"background-color: rgba({r},{g},60,0.35)"
    return [_css(v) for v in col]

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 Portfolio Constructor")
    st.divider()

    inv_strategy = st.selectbox(
        "Investment Strategy",
        INVESTMENT_STRATEGIES,
        help="\n".join(f"**{k}**: {v}" for k, v in INVESTMENT_DESCRIPTIONS.items()),
    )

    n_stocks = st.number_input(
        "Number of Investments",
        min_value=2,
        max_value=50,
        value=10,
        step=1,
    )

    weight_strategy = st.selectbox(
        "Weighting Strategy",
        WEIGHTING_STRATEGIES,
        help="\n".join(f"**{k}**: {v}" for k, v in WEIGHTING_DESCRIPTIONS.items()),
    )

    # Tickers are known immediately from the fallback list for the chosen strategy
    sidebar_tickers = FALLBACK_TICKERS[inv_strategy][:int(n_stocks)]

    custom_weights = None
    if weight_strategy == "Custom":
        st.caption("Weights must sum to exactly 100%.")
        raw_weights = []
        for t in sidebar_tickers:
            w = st.number_input(
                t,
                min_value=0.0,
                max_value=100.0,
                value=round(100.0 / len(sidebar_tickers), 1),
                step=0.5,
                key=f"cw_{t}_{inv_strategy}",
                format="%.1f",
            )
            raw_weights.append(w)
        total_w = sum(raw_weights)
        if abs(total_w - 100.0) < 0.01:
            st.success(f"Total: {total_w:.1f}%")
        else:
            st.warning(f"Total: {total_w:.1f}% — must equal 100%")
        # Normalise regardless so compute always works
        custom_weights = [w / total_w for w in raw_weights] if total_w > 0 else None

    benchmark_label = st.selectbox("Benchmark", list(BENCHMARKS.keys()), index=0)
    benchmark_ticker = BENCHMARKS[benchmark_label]
    if benchmark_ticker == "__custom__":
        benchmark_ticker = st.text_input("Benchmark ticker", "SPY").upper().strip()

    tenor_label = st.selectbox(
        "Risk-Free Rate",
        list(TREASURY_TENORS.keys()),
        index=0,
        help="Live US Treasury yield fetched from Yahoo Finance, updated each rebalancing period.",
    )
    tenor_ticker = TREASURY_TENORS[tenor_label]

    horizon_label = st.selectbox("Investment Horizon", list(HORIZONS.keys()), index=2)
    horizon_days = HORIZONS[horizon_label]

    st.divider()
    compute_btn = st.button("Compute Portfolio", type="primary", use_container_width=True)

    st.divider()
    if st.button("⏹ Stop App", use_container_width=True):
        os.kill(os.getpid(), signal.SIGTERM)

# ── Compute ────────────────────────────────────────────────────────────────────
if compute_btn:
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=horizon_days)

    # Custom mode uses the sidebar tickers directly — no screener call needed
    if weight_strategy == "Custom":
        tickers = sidebar_tickers
    else:
        with st.spinner(f"Screening {inv_strategy.lower()} stocks…"):
            tickers = screen_stocks(inv_strategy, int(n_stocks))

    all_fetch = list(tickers)
    if benchmark_ticker and benchmark_ticker not in all_fetch:
        all_fetch.append(benchmark_ticker)

    with st.spinner("Fetching market data…"):
        prices_raw = fetch_prices(all_fetch, str(start_date), str(end_date))
        yield_series = fetch_treasury_yield(tenor_ticker, str(start_date), str(end_date))

    if prices_raw.empty:
        st.error("No market data returned. Try a different strategy or horizon.")
        st.stop()

    bench_prices = None
    if benchmark_ticker and benchmark_ticker in prices_raw.columns:
        bench_prices = prices_raw[[benchmark_ticker]].copy()

    valid_tickers = [
        t for t in tickers
        if t in prices_raw.columns and prices_raw[t].notna().any()
    ]
    if not valid_tickers:
        st.error("No valid price data found for the screened tickers.")
        st.stop()

    # bfill after ffill so stocks with a shorter history don't truncate the
    # entire DataFrame — early NaN rows are filled backward from first traded price.
    prices = prices_raw[valid_tickers].ffill().bfill()
    prices = prices.dropna(axis=1, how="all")  # drop any ticker with zero data
    valid_tickers = [t for t in valid_tickers if t in prices.columns]
    if len(prices) < 30 or not valid_tickers:
        st.error("Not enough trading data for this horizon. Try a longer period.")
        st.stop()

    returns = prices.pct_change().dropna()

    # Build a stepped daily rf series aligned to the price index.
    # Falls back to 0.05 if the yield fetch failed (empty Series).
    if yield_series.empty:
        rf_series = 0.05
    else:
        rf_series = build_rf_series(yield_series, prices.index, DEFAULT_REBAL)

    with st.spinner("Computing weights…"):
        try:
            target_weights = compute_target_weights(
                weight_strategy, valid_tickers, returns
            )
        except Exception as e:
            st.warning(f"Optimisation failed ({e}) — falling back to equal weight.")
            target_weights = pd.Series(
                np.ones(len(valid_tickers)) / len(valid_tickers), index=valid_tickers
            )

    portfolio_values = simulate_portfolio(prices, target_weights, DEFAULT_REBAL)

    bench_values = None
    if bench_prices is not None:
        bp = bench_prices.reindex(portfolio_values.index).ffill().dropna()
        if not bp.empty:
            bench_values = bp[benchmark_ticker] / bp[benchmark_ticker].iloc[0]
            bench_values.name = benchmark_label

    asset_values = {
        t: (prices[t].reindex(portfolio_values.index).ffill() /
            prices[t].reindex(portfolio_values.index).ffill().iloc[0])
        for t in valid_tickers
    }

    st.session_state["results"] = {
        "portfolio_values": portfolio_values,
        "bench_values": bench_values,
        "asset_values": asset_values,
        "target_weights": target_weights,
        "prices": prices,
        "returns": returns,
        "inv_strategy": inv_strategy,
        "weight_strategy": weight_strategy,
        "benchmark_label": benchmark_label if bench_values is not None else None,
        "benchmark_ticker": benchmark_ticker if bench_values is not None else None,
        "horizon_label": horizon_label,
        "rf_rate": rf_series,
        "tenor_label": tenor_label,
        "tickers": valid_tickers,
    }

# ── Display ────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.title("Investment Portfolio")
    st.markdown("---")
    col, _ = st.columns([2, 1])
    with col:
        st.info(
            "Configure your portfolio in the sidebar and click **Compute Portfolio** to get started.\n\n"
            "The app will automatically screen stocks matching your investment strategy, "
            "apply your chosen weighting method, and plot performance against the benchmark "
            "over your selected horizon."
        )
    st.stop()

r = st.session_state["results"]
pv = r["portfolio_values"]
bv = r["bench_values"]
tw = r["target_weights"]
rf = r["rf_rate"]

ROLLING_WINDOWS = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504}

# ── Page header ────────────────────────────────────────────────────────────────
st.title("Investment Portfolio")
st.caption(
    f"{r['inv_strategy']} · {r['weight_strategy']} · "
    f"{r['horizon_label']} · rf: {r.get('tenor_label', 'fixed')} · "
    + (f"vs {r['benchmark_label']}" if r["benchmark_label"] else "no benchmark")
)

# ── Main chart ─────────────────────────────────────────────────────────────────
fig = go.Figure()

fig.add_trace(go.Scatter(
    x=pv.index,
    y=(pv - 1) * 100,
    mode="lines",
    name=f"{r['inv_strategy']} Portfolio",
    line=dict(width=2.5, color="#2563EB"),
    hovertemplate="%{y:.2f}%<extra>Portfolio</extra>",
))

if bv is not None:
    fig.add_trace(go.Scatter(
        x=bv.index,
        y=(bv - 1) * 100,
        mode="lines",
        name=r["benchmark_label"],
        line=dict(width=1.5, color="#6B7280", dash="dash"),
        hovertemplate="%{y:.2f}%<extra>" + r["benchmark_label"] + "</extra>",
    ))

# Individual holdings as toggle-able traces
for ticker, av in r["asset_values"].items():
    fig.add_trace(go.Scatter(
        x=av.index,
        y=(av - 1) * 100,
        mode="lines",
        name=ticker,
        opacity=0.45,
        line=dict(width=1),
        visible="legendonly",
        hovertemplate="%{y:.2f}%<extra>" + ticker + "</extra>",
    ))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Cumulative Return (%)",
    template="plotly_white",
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom", y=1.01,
        xanchor="right", x=1,
        font=dict(size=12),
    ),
    height=480,
    margin=dict(t=40, b=40, l=60, r=20),
)
st.plotly_chart(fig, use_container_width=True)

# ── KPI cards ──────────────────────────────────────────────────────────────────
st.divider()

# Rolling toggle — right-aligned
ctrl_left, ctrl_mid, ctrl_right = st.columns([3, 1, 1])
with ctrl_mid:
    rolling_on = st.toggle("Rolling", value=False)
with ctrl_right:
    window_label = st.selectbox(
        "Window",
        list(ROLLING_WINDOWS.keys()),
        index=2,
        disabled=not rolling_on,
        label_visibility="collapsed",
    )

# Slice series to trailing window when rolling is active
if rolling_on:
    n_days = ROLLING_WINDOWS[window_label]
    pv_m = pv.iloc[-n_days:] if len(pv) > n_days else pv
    bv_m = bv.iloc[-n_days:] if bv is not None and len(bv) > n_days else bv
    window_note = f"Trailing {window_label}"
else:
    pv_m, bv_m = pv, bv
    window_note = "Full period"

port_metrics = m.compute_metrics(pv_m, bv_m, rf)
st.caption(f"Metrics: {window_note}")

row1 = st.columns(4)
row1[0].metric("Total Return", pct(port_metrics["Total Return"]))
row1[1].metric("Annualised Return", pct(port_metrics["Annualized Return"]))
row1[2].metric("Volatility", pct(port_metrics["Volatility (Ann.)"]))
row1[3].metric("Sharpe Ratio", num(port_metrics["Sharpe Ratio"]))

row2 = st.columns(4)
row2[0].metric("Max Drawdown", pct(port_metrics["Max Drawdown"]))
row2[1].metric("Sortino Ratio", num(port_metrics["Sortino Ratio"]))
row2[2].metric("Calmar Ratio", num(port_metrics["Calmar Ratio"]))
row2[3].metric("Win Rate", pct(port_metrics["Win Rate"]))

if bv is not None:
    bench_metrics = m.compute_metrics(bv_m, None, rf)
    st.divider()
    row3 = st.columns(4)
    row3[0].metric("Beta", num(port_metrics.get("Beta", float("nan"))))
    row3[1].metric("Alpha (Ann.)", pct(port_metrics.get("Alpha (Ann.)", float("nan"))))
    row3[2].metric(f"{r['benchmark_label']} Return", pct(bench_metrics["Annualized Return"]))
    row3[3].metric(f"{r['benchmark_label']} Sharpe", num(bench_metrics["Sharpe Ratio"]))

# ── Detail tabs ────────────────────────────────────────────────────────────────
tab_attr, tab_holdings = st.tabs(["Attribution", "Holdings"])

with tab_attr:
    # Stacked area — cumulative return contribution per asset
    ret_attr = m.return_attribution(tw, r["asset_values"])
    fig_stack = go.Figure()
    for ticker in r["tickers"]:
        fig_stack.add_trace(go.Scatter(
            x=ret_attr.index,
            y=(ret_attr[ticker] * 100).round(3),
            name=ticker,
            mode="lines",
            stackgroup="one",
            hovertemplate="%{y:.2f}%<extra>" + ticker + "</extra>",
        ))
    fig_stack.update_layout(
        title="Return Contribution by Asset (stacked)",
        xaxis_title="Date",
        yaxis_title="Contribution to Portfolio Return (%)",
        template="plotly_white",
        hovermode="x unified",
        height=400,
        margin=dict(t=50, b=40),
    )
    st.plotly_chart(fig_stack, use_container_width=True)

    col_ret, col_risk = st.columns(2)

    # Total return contribution per asset — horizontal bar
    with col_ret:
        total_contrib = pd.Series(
            {t: tw[t] * m.total_return(r["asset_values"][t]) for t in r["tickers"]}
        ).sort_values(ascending=True)
        bar_colors = ["#EF4444" if v < 0 else "#2563EB" for v in total_contrib]
        fig_rc = go.Figure(go.Bar(
            x=total_contrib.values * 100,
            y=total_contrib.index.tolist(),
            orientation="h",
            marker_color=bar_colors,
            text=[f"{v:.1f}%" for v in total_contrib.values * 100],
            textposition="outside",
        ))
        fig_rc.update_layout(
            title="Total Return Contribution",
            xaxis_title="Contribution (%)",
            template="plotly_white",
            height=max(300, len(r["tickers"]) * 34 + 80),
            margin=dict(t=50, b=20, l=10, r=60),
        )
        st.plotly_chart(fig_rc, use_container_width=True)

    # Risk attribution — % of portfolio variance per asset
    with col_risk:
        risk_attr = m.risk_attribution(tw, r["returns"])
        fig_risk = go.Figure(go.Pie(
            labels=risk_attr.index.tolist(),
            values=risk_attr["Variance %"].round(2).tolist(),
            hole=0.44,
            textinfo="label+percent",
            textposition="outside",
        ))
        fig_risk.update_layout(
            title="Risk Contribution (% of Portfolio Variance)",
            showlegend=False,
            height=max(300, len(r["tickers"]) * 34 + 80),
            margin=dict(t=50, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    # Attribution summary table
    attr_rows = []
    for ticker in r["tickers"]:
        av = r["asset_values"][ticker]
        rc = risk_attr.loc[ticker, "Variance %"]
        ret_c = tw[ticker] * m.total_return(av)
        attr_rows.append({
            "Ticker": ticker,
            "Weight": tw[ticker],
            "Asset Return": m.total_return(av),
            "Return Contrib": ret_c,
            "Risk Contrib": rc / 100,
            "Return/Risk": ret_c / (rc / 100) if rc > 0 else float("nan"),
        })
    df_attr = pd.DataFrame(attr_rows).set_index("Ticker")
    st.dataframe(
        df_attr.style.format({
            "Weight": "{:.1%}",
            "Asset Return": "{:.2%}",
            "Return Contrib": "{:.2%}",
            "Risk Contrib": "{:.2%}",
            "Return/Risk": "{:.2f}",
        }).apply(_rdylgn, subset=["Return Contrib", "Return/Risk"]),
        use_container_width=True,
        height=min(60 + len(r["tickers"]) * 38, 500),
    )

with tab_holdings:
    col_weights, col_corr = st.columns([1, 2])

    with col_weights:
        fig_bar = go.Figure(go.Bar(
            x=tw.index.tolist(),
            y=(tw.values * 100).round(1).tolist(),
            marker_color="#2563EB",
            text=[f"{v:.1f}%" for v in tw.values * 100],
            textposition="outside",
        ))
        fig_bar.update_layout(
            title="Portfolio Weights",
            xaxis_title="", yaxis_title="Weight (%)",
            template="plotly_white", height=320,
            margin=dict(t=40, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_corr:
        if len(r["tickers"]) > 1:
            corr = r["returns"].corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                title="Return Correlations",
            )
            fig_corr.update_layout(height=320, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_corr, use_container_width=True)

    rows = []
    for ticker in r["tickers"]:
        av = r["asset_values"][ticker]
        rows.append({
            "Ticker": ticker,
            "Weight": tw[ticker],
            "Total Return": m.total_return(av),
            "Ann. Return": m.annualized_return(av),
            "Volatility": m.annualized_volatility(av),
            "Max Drawdown": m.max_drawdown(av),
            "Sharpe": m.sharpe_ratio(av, rf),
        })
    df_h = pd.DataFrame(rows).set_index("Ticker")
    st.dataframe(
        df_h.style.format({
            "Weight": "{:.1%}",
            "Total Return": "{:.2%}",
            "Ann. Return": "{:.2%}",
            "Volatility": "{:.2%}",
            "Max Drawdown": "{:.2%}",
            "Sharpe": "{:.2f}",
        }).apply(_rdylgn, subset=["Ann. Return", "Sharpe"]),
        use_container_width=True,
        height=min(60 + len(r["tickers"]) * 38, 520),
    )
