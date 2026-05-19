# Architecture & Design

## Purpose

This document describes the initial architecture for a risk treasury-driven PnL dashboard using Streamlit, Yahoo Finance data, and Plotly visualization.

## Core Components

- `app.py`
  - Main Streamlit application
  - Controls user inputs for portfolio composition, horizon, and stress scenarios
  - Loads market data from Yahoo Finance via `yfinance`
  - Computes returns, cumulative PnL, and stress-adjusted scenarios
  - Renders interactive charts and data tables

- `requirements.txt`
  - Lists the required Python packages for the dashboard

- `README.md`
  - Setup instructions, usage, and project overview

## Data Flow

1. User provides tickers, weights, horizon, and date range.
2. Application downloads historical closing prices from Yahoo Finance.
3. Returns are computed and weighted by portfolio allocation.
4. Cumulative PnL is displayed along with optional stress-test impact.

## Future Enhancements

- Add transaction cost and treasury yield modeling
- Implement detailed risk metrics: VaR, CVaR, drawdown, liquidity risk
- Add scenario selectors for macroeconomic events
- Build portfolio optimization and asset allocation modules
- Persist dashboard state or export reports
