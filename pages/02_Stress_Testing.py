import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from portfolio.stress import (
    HISTORICAL_SCENARIOS,
    apply_custom_shock,
    apply_uniform_shock,
    correlation_sensitivity,
    run_historical_scenario,
    volatility_sensitivity,
)

# ── Helpers ────────────────────────────────────────────────────────────────────
def pct(v: float) -> str:
    return f"{v:.2%}" if v == v else "—"

def signed_pct(v: float) -> str:
    return f"+{v:.2%}" if v > 0 else f"{v:.2%}" if v == v else "—"

# ── Guard: portfolio must be built first ───────────────────────────────────────
if "results" not in st.session_state:
    st.title("⚠️ Stress Testing")
    st.info("Build a portfolio on the **Portfolio Constructor** page first, then come back here.")
    st.stop()

r = st.session_state["results"]
tw = r["target_weights"]
tickers = r["tickers"]
returns = r["returns"]
# rf_rate may be a pd.Series (live Treasury yield) or a float fallback
rf = r["rf_rate"]
# For sensitivity analysis we need a scalar rf; use mean of the series if applicable
rf_scalar = float(rf.mean()) if isinstance(rf, pd.Series) else float(rf)

bench_ticker = r.get("benchmark_ticker")

st.title("⚠️ Stress Testing & Scenario Analysis")
st.caption(
    f"Portfolio: {r['inv_strategy']} · {r['weight_strategy']} · {len(tickers)} stocks"
)
st.divider()

tab_hist, tab_shock, tab_sens = st.tabs([
    "Historical Scenarios",
    "Custom Shock",
    "Sensitivity Analysis",
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — HISTORICAL SCENARIOS
# ══════════════════════════════════════════════════════════════════════════════
with tab_hist:
    st.subheader("Historical Scenario Replay")
    st.caption(
        "Applies your current portfolio weights to actual market returns during each crisis. "
        "Stocks that didn't exist at the time are excluded and weights redistributed."
    )

    selected = st.multiselect(
        "Select scenarios to run",
        list(HISTORICAL_SCENARIOS.keys()),
        default=["2008 Financial Crisis", "COVID-19 Crash", "2022 Rate Hike Selloff"],
    )
    run_btn = st.button("Run Scenarios", type="primary")

    if run_btn and selected:
        results_store = {}
        progress = st.progress(0, text="Running scenarios…")

        for i, name in enumerate(selected):
            meta = HISTORICAL_SCENARIOS[name]
            res = run_historical_scenario(
                tickers, tw, meta["start"], meta["end"], bench_ticker
            )
            results_store[name] = res
            progress.progress((i + 1) / len(selected), text=f"Ran: {name}")

        progress.empty()
        st.session_state["scenario_results"] = results_store

    scenario_results = st.session_state.get("scenario_results", {})

    if scenario_results:
        # ── Portfolio path chart ──
        fig = go.Figure()
        for name, res in scenario_results.items():
            if res is None:
                continue
            meta = HISTORICAL_SCENARIOS[name]
            port = res["portfolio"]
            # Normalise x-axis to "days into crisis"
            days = list(range(len(port)))
            fig.add_trace(go.Scatter(
                x=days,
                y=(port.values - 1) * 100,
                mode="lines",
                name=name,
                line=dict(width=2, color=meta["color"]),
                hovertemplate="Day %{x}: %{y:.2f}%<extra>" + name + "</extra>",
            ))

        fig.add_hline(y=0, line_dash="dash", line_color="#9CA3AF", annotation_text="Breakeven")
        fig.update_layout(
            title="Portfolio Return During Each Crisis (Day 0 = start of scenario)",
            xaxis_title="Trading Days into Crisis",
            yaxis_title="Cumulative Return (%)",
            template="plotly_white",
            hovermode="x unified",
            height=420,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Metrics comparison table ──
        st.subheader("Scenario Metrics")
        rows = []
        for name, res in scenario_results.items():
            meta = HISTORICAL_SCENARIOS[name]
            if res is None:
                rows.append({
                    "Scenario": name,
                    "Period": f"{meta['start']} → {meta['end']}",
                    "Total Loss": "No data",
                    "Max Drawdown": "—",
                    "Worst Day": "—",
                    "Duration (days)": "—",
                    "Stocks with data": "0 / " + str(len(tickers)),
                })
                continue
            rows.append({
                "Scenario": name,
                "Period": f"{meta['start']} → {meta['end']}",
                "Total Loss": pct(res["total_loss"]),
                "Max Drawdown": pct(res["max_drawdown"]),
                "Worst Day": pct(res["worst_day"]),
                "Duration (days)": res["duration_days"],
                "Stocks with data": f"{len(res['available_tickers'])} / {len(tickers)}",
            })

        df_table = pd.DataFrame(rows).set_index("Scenario")
        st.dataframe(df_table, use_container_width=True)

        # ── Missing ticker notes ──
        for name, res in scenario_results.items():
            if res and res["missing_tickers"]:
                st.caption(
                    f"**{name}**: {', '.join(res['missing_tickers'])} had no data for this period "
                    f"— weights redistributed across remaining stocks."
                )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CUSTOM SHOCK
# ══════════════════════════════════════════════════════════════════════════════
with tab_shock:
    st.subheader("Custom Shock")
    st.caption("Instantly apply a hypothetical market shock to your current portfolio and see the P&L impact.")

    shock_mode = st.radio(
        "Shock type",
        ["Uniform shock (all assets)", "Per-asset shock"],
        horizontal=True,
    )

    if shock_mode == "Uniform shock (all assets)":
        shock_val = st.slider(
            "Market shock (%)",
            min_value=-60,
            max_value=30,
            value=-20,
            step=1,
            format="%d%%",
        ) / 100
        shock_result = apply_uniform_shock(tw, shock_val)

    else:
        st.caption("Set a % shock for each stock (negative = decline, positive = gain):")
        per_asset = {}
        cols = st.columns(min(len(tickers), 5))
        for i, t in enumerate(tickers):
            with cols[i % len(cols)]:
                per_asset[t] = st.number_input(
                    t, min_value=-100, max_value=100, value=-20,
                    step=1, key=f"shock_{t}", format="%d",
                ) / 100
        shock_result = apply_custom_shock(tw, per_asset)

    portfolio_impact = shock_result["portfolio_impact"]
    contributions = shock_result["asset_contributions"]

    # ── Impact summary cards ──
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Portfolio Impact", signed_pct(portfolio_impact))
    c2.metric("Best contributor", max(contributions, key=contributions.get),
              signed_pct(max(contributions.values())))
    c3.metric("Worst contributor", min(contributions, key=contributions.get),
              signed_pct(min(contributions.values())))

    # ── Waterfall / contribution bar ──
    sorted_c = dict(sorted(contributions.items(), key=lambda x: x[1]))
    bar_colors = ["#EF4444" if v < 0 else "#22C55E" for v in sorted_c.values()]

    fig_shock = go.Figure(go.Bar(
        x=list(sorted_c.values()),
        y=list(sorted_c.keys()),
        orientation="h",
        marker_color=bar_colors,
        text=[signed_pct(v) for v in sorted_c.values()],
        textposition="outside",
    ))
    fig_shock.add_vline(x=0, line_color="#6B7280")
    fig_shock.update_layout(
        title="Contribution to Portfolio P&L",
        xaxis_title="P&L Contribution (%)",
        xaxis_tickformat=".1%",
        template="plotly_white",
        height=max(300, len(tickers) * 36 + 80),
        margin=dict(t=50, b=20, l=10, r=80),
    )
    st.plotly_chart(fig_shock, use_container_width=True)

    # ── Detail table ──
    df_shock = pd.DataFrame({
        "Weight": tw,
        "Shock Applied": pd.Series(shock_result["asset_impacts"]),
        "Portfolio Contribution": pd.Series(contributions),
    })
    st.dataframe(
        df_shock.style.format({
            "Weight": "{:.1%}",
            "Shock Applied": "{:+.1%}",
            "Portfolio Contribution": "{:+.2%}",
        }),
        use_container_width=True,
        height=min(60 + len(tickers) * 38, 480),
    )

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SENSITIVITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_sens:
    st.subheader("Sensitivity Analysis")
    st.caption(
        "See how portfolio metrics change as market conditions deviate from historical norms."
    )

    sens_var = st.radio(
        "Sensitivity variable",
        ["Volatility Scale", "Correlation Intensity"],
        horizontal=True,
    )

    if sens_var == "Volatility Scale":
        st.markdown(
            "Scales all asset volatilities by a multiplier while keeping expected returns fixed. "
            "1.0× = historical volatility."
        )
        df_sens = volatility_sensitivity(tw, returns, rf=rf_scalar)

        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(
            x=df_sens["Vol Scale"],
            y=df_sens["Portfolio Vol (Ann.)"] * 100,
            mode="lines", name="Portfolio Volatility",
            line=dict(color="#2563EB", width=2),
            yaxis="y1",
        ))
        fig_vol.add_trace(go.Scatter(
            x=df_sens["Vol Scale"],
            y=df_sens["Sharpe Ratio"],
            mode="lines", name="Sharpe Ratio",
            line=dict(color="#22C55E", width=2, dash="dash"),
            yaxis="y2",
        ))
        fig_vol.add_vline(x=1.0, line_dash="dot", line_color="#9CA3AF",
                          annotation_text="Historical", annotation_position="top right")
        fig_vol.update_layout(
            title="Portfolio Volatility & Sharpe vs Volatility Scale",
            xaxis_title="Volatility Scale (1.0 = historical)",
            yaxis=dict(title="Portfolio Vol (%)", ticksuffix="%"),
            yaxis2=dict(title="Sharpe Ratio", overlaying="y", side="right"),
            template="plotly_white",
            hovermode="x unified",
            height=400,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_vol, use_container_width=True)

        # Key readings — pick the row whose Vol Scale is closest to the target
        hist_row = df_sens.iloc[(df_sens["Vol Scale"] - 1.0).abs().argmin()]
        double_row = df_sens.iloc[(df_sens["Vol Scale"] - 2.0).abs().argmin()]
        half_row = df_sens.iloc[(df_sens["Vol Scale"] - 0.5).abs().argmin()]
        cols = st.columns(3)
        cols[0].metric("At 0.5× vol", pct(half_row["Portfolio Vol (Ann.)"]),
                       f"Sharpe {half_row['Sharpe Ratio']:.2f}")
        cols[1].metric("At 1.0× vol (historical)", pct(hist_row["Portfolio Vol (Ann.)"]),
                       f"Sharpe {hist_row['Sharpe Ratio']:.2f}")
        cols[2].metric("At 2.0× vol", pct(double_row["Portfolio Vol (Ann.)"]),
                       f"Sharpe {double_row['Sharpe Ratio']:.2f}")

    else:
        st.markdown(
            "Blends from the historical correlation structure toward perfect correlation "
            "(all assets move identically). Shows how diversification erodes under stress."
        )
        if len(tickers) < 2:
            st.warning("Correlation sensitivity requires at least 2 assets.")
        else:
            df_corr = correlation_sensitivity(tw, returns)

            fig_corr = go.Figure()
            fig_corr.add_trace(go.Scatter(
                x=df_corr["Correlation Intensity"],
                y=df_corr["Portfolio Vol (Ann.)"] * 100,
                mode="lines",
                name="Portfolio Volatility",
                line=dict(color="#2563EB", width=2),
                fill="tozeroy",
                fillcolor="rgba(37,99,235,0.08)",
            ))
            fig_corr.add_vline(x=0, line_dash="dot", line_color="#9CA3AF",
                               annotation_text="Historical corr.", annotation_position="top right")
            fig_corr.add_vline(x=1, line_dash="dot", line_color="#EF4444",
                               annotation_text="Perfect corr.", annotation_position="top left")
            fig_corr.update_layout(
                title="Portfolio Volatility vs Correlation Intensity",
                xaxis_title="Correlation Intensity (0 = historical, 1 = perfect)",
                yaxis_title="Portfolio Vol (Ann. %)",
                yaxis_ticksuffix="%",
                template="plotly_white",
                hovermode="x unified",
                height=400,
            )
            st.plotly_chart(fig_corr, use_container_width=True)

            hist_vol = df_corr.iloc[0]["Portfolio Vol (Ann.)"]
            perfect_vol = df_corr.iloc[-1]["Portfolio Vol (Ann.)"]
            diversification_benefit = (perfect_vol - hist_vol) / hist_vol

            c1, c2, c3 = st.columns(3)
            c1.metric("Historical vol", pct(hist_vol))
            c2.metric("Perfect-correlation vol", pct(perfect_vol))
            c3.metric("Vol increase if all corr = 1",
                      f"+{diversification_benefit:.1%}",
                      help="How much extra risk you'd carry if diversification completely broke down.")
