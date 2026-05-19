import datetime
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(
    page_title="PnL Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Risk Treasury PnL Dashboard")
st.markdown(
    "Use this dashboard to analyze portfolio performance, horizon-based PnL, and stress-testing scenarios with Yahoo Finance data."
)

with st.sidebar:
    st.header("Portfolio Inputs")
    tickers = st.text_input(
        "Equity tickers (comma-separated)", "AAPL, MSFT, AMZN"
    )
    weights = st.text_input(
        "Portfolio weights (comma-separated)", "0.4, 0.3, 0.3"
    )
    horizon_months = st.slider(
        "Investment horizon (months)", min_value=1, max_value=60, value=12
    )
    start_date = st.date_input(
        "History start date",
        value=datetime.date.today() - datetime.timedelta(days=365),
        max_value=datetime.date.today(),
    )
    end_date = st.date_input(
        "History end date",
        value=datetime.date.today(),
        max_value=datetime.date.today(),
    )
    st.header("Stress Testing")
    shock_pct = st.slider(
        "Daily shock magnitude (%)",
        min_value=0.0,
        max_value=15.0,
        value=5.0,
        step=0.5,
    )
    show_stress = st.checkbox("Show stress scenario", value=True)

if not tickers:
    st.warning("Enter at least one ticker symbol to load data.")
    st.stop()

clean_tickers = [t.strip().upper() for t in tickers.split(",") if t.strip()]
weights_list = [float(w.strip()) for w in weights.split(",") if w.strip()]

if len(weights_list) != len(clean_tickers):
    st.error("The number of weights must match the number of tickers.")
    st.stop()

weights_series = pd.Series(weights_list, index=clean_tickers)
weights_series = weights_series / weights_series.sum()

@st.cache_data

def load_data(tickers, start, end):
    raw = yf.download(tickers, start=start, end=end, progress=False, group_by="ticker")
    return raw

with st.spinner("Loading market data..."):
    raw_data = load_data(clean_tickers, start_date, end_date)

st.subheader("Market Data Summary")
if raw_data.empty:
    st.warning("No data returned from Yahoo Finance for the selected date range.")
    st.stop()

if len(clean_tickers) == 1:
    prices = raw_data["Close"].to_frame(name=clean_tickers[0])
else:
    prices = raw_data["Close"].copy()

returns = prices.pct_change().dropna()
weighted_returns = returns.dot(weights_series)

cumulative_returns = (1 + returns).cumprod() - 1
portfolio_cumulative = (1 + weighted_returns).cumprod() - 1

col1, col2 = st.columns(2)
col1.metric("Start Date", start_date)
col1.metric("End Date", end_date)
col1.metric("Horizon (months)", horizon_months)
col2.metric("Portfolio Value Weighting", "Yes")
col2.metric("Number of assets", len(clean_tickers))
col2.metric("Latest cumulative return", f"{portfolio_cumulative.iloc[-1] * 100:.2f}%")

st.subheader("Portfolio PnL & Returns")
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=portfolio_cumulative.index,
        y=portfolio_cumulative.values.flatten() * 100,
        mode="lines",
        name="Portfolio Cumulative Return",
    )
)
for ticker in clean_tickers:
    fig.add_trace(
        go.Scatter(
            x=cumulative_returns.index,
            y=cumulative_returns[ticker] * 100,
            mode="lines",
            name=f"{ticker} Cumulative Return",
            opacity=0.6,
        )
)
fig.update_layout(
    title="Cumulative Returns (%)",
    xaxis_title="Date",
    yaxis_title="Return (%)",
    legend_title="Series",
    template="plotly_white",
)
st.plotly_chart(fig, use_container_width=True)

if show_stress:
    st.subheader("Stress Scenario")
    shock_label = f"Simulated {shock_pct:.1f}% daily shock"
    stressed_returns = returns - shock_pct / 100.0
    stressed_cumulative = (1 + stressed_returns).cumprod() - 1
    stressed_portfolio = (1 + stressed_returns.dot(weights_series)).cumprod() - 1

    fig2 = go.Figure()
    fig2.add_trace(
        go.Scatter(
            x=portfolio_cumulative.index,
            y=portfolio_cumulative.values.flatten() * 100,
            mode="lines",
            name="Base Portfolio",
        )
    )
    fig2.add_trace(
        go.Scatter(
            x=stressed_portfolio.index,
            y=stressed_portfolio.values.flatten() * 100,
            mode="lines",
            name=shock_label,
        )
    )
    fig2.update_layout(
        title="Base vs Stress Portfolio Cumulative Returns (%)",
        xaxis_title="Date",
        yaxis_title="Return (%)",
        template="plotly_white",
    )
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Raw Closing Prices")
st.dataframe(prices.tail(10))
