# PnL Dashboard

A Streamlit-based Profit & Loss dashboard for equity portfolios with risk, treasury, and stress-testing capabilities.

## Project Scope

This project will pull real-world finance data from Yahoo Finance using `yfinance`, analyze portfolio returns and risk, and visualize PnL across investment horizons. The initial setup includes the dashboard application skeleton, required dependencies, and supporting documentation.

## Features

- Equity market data retrieval from Yahoo Finance
- Portfolio strategy and investment horizon inputs
- Risk-aware PnL visualization
- Stress testing configuration for portfolio scenarios
- Interactive charts with Plotly

## Installation

1. Create a Python environment (recommended):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

Start the Streamlit app:

```bash
streamlit run app.py
```

## Project Structure

- `app.py` - Streamlit dashboard entry point
- `requirements.txt` - Python dependencies
- `.gitignore` - Git ignore rules
- `docs/architecture.md` - Project architecture and design notes

## Next Steps

1. Define portfolio strategy inputs (weights, asset classes, cash allocation)
2. Add risk/treasury-specific metrics (VaR, CVaR, drawdown, liquidity)
3. Implement stress testing scenarios (market shocks, rate changes, volatility spikes)
4. Expand dashboards with scenario comparison and sensitivity analysis

## Notes

This repository is intended as the foundation for a risk treasury-based PnL dashboard. The current setup includes the core dependencies and a starter Streamlit app for rapid development.
