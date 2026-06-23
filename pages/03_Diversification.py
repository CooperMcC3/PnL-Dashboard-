import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from portfolio.diversification import (
    diversification_score,
    fetch_ticker_meta,
    cluster_order,
)

# ── Guard ──────────────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.title("Diversification Analysis")
    st.info("Build a portfolio on the **Investment Portfolio** page first, then come back here.")
    st.stop()

r = st.session_state["results"]
tw = r["target_weights"]
tickers = r["tickers"]
returns = r["returns"]

# ── Helpers ────────────────────────────────────────────────────────────────────
def pct(v): return f"{v:.1%}" if v == v else "—"
def _score_color(s):
    if s >= 75: return "#16A34A"
    if s >= 60: return "#CA8A04"
    if s >= 40: return "#EA580C"
    return "#DC2626"
def _score_label(s):
    if s >= 90: return "Excellent"
    if s >= 75: return "Very Good"
    if s >= 60: return "Good"
    if s >= 40: return "Fair"
    return "Poor"

# ── Fetch metadata (cached per ticker set) ─────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def _get_meta(ticker_tuple):
    return fetch_ticker_meta(list(ticker_tuple))

st.title("Diversification Analysis")
st.caption(
    f"{r['inv_strategy']} · {r['weight_strategy']} · "
    f"{len(tickers)} stocks"
)
st.divider()

with st.spinner("Fetching sector & geographic data…"):
    meta = _get_meta(tuple(tickers))

score_data = diversification_score(tw, returns, meta)
score = score_data["total"]
color = _score_color(score)
label = _score_label(score)

# ══════════════════════════════════════════════════════════════════════════════
# HEADLINE SCORE
# ══════════════════════════════════════════════════════════════════════════════
col_gauge, col_stats = st.columns([1, 2])

with col_gauge:
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"size": 28, "color": color}},
        title={"text": f"<b>Diversification Score</b><br><span style='color:{color};font-size:18px'>{label}</span>"},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "white",
            "steps": [
                {"range": [0,  40], "color": "#FEE2E2"},
                {"range": [40, 60], "color": "#FEF3C7"},
                {"range": [60, 75], "color": "#D1FAE5"},
                {"range": [75, 90], "color": "#A7F3D0"},
                {"range": [90, 100], "color": "#6EE7B7"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.8,
                "value": score,
            },
        },
    ))
    fig_gauge.update_layout(height=280, margin=dict(t=30, b=0, l=20, r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

with col_stats:
    st.markdown("#### Key Metrics")
    s1, s2 = st.columns(2)
    s1.metric("HHI (weight)", f"{score_data['hhi']:.4f}",
              help="Herfindahl-Hirschman Index. Lower = more spread. 1/n is perfect equality.")
    s2.metric("Effective Assets", f"{score_data['effective_n']:.1f} / {len(tickers)}",
              help="Equivalent number of equal-weight assets — how many independent bets you actually have.")
    s3, s4 = st.columns(2)
    s3.metric("Sectors", score_data["n_sectors"])
    s4.metric("Countries", score_data["n_countries"])
    s5, s6 = st.columns(2)
    s5.metric("Avg Pairwise Correlation", f"{score_data['avg_correlation']:.3f}",
              help="Mean correlation across all stock pairs. Lower = better diversification.")
    s6.metric("Largest Single Weight", pct(float(tw.max())),
              help="The biggest single position as a % of the portfolio.")

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SCORE BREAKDOWN
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("Score Breakdown")

comp = score_data["components"]
max_comp = score_data["max_components"]
labels = list(comp.keys())
scored = [comp[k] for k in labels]
remaining = [max_comp[k] - comp[k] for k in labels]

fig_break = go.Figure()
fig_break.add_trace(go.Bar(
    name="Score",
    x=labels,
    y=scored,
    marker_color=[_score_color(s / m * 100) for s, m in zip(scored, [max_comp[k] for k in labels])],
    text=[f"{s:.1f}" for s in scored],
    textposition="inside",
))
fig_break.add_trace(go.Bar(
    name="Remaining",
    x=labels,
    y=remaining,
    marker_color="#E5E7EB",
    text=[f"/ {max_comp[k]}" for k in labels],
    textposition="inside",
))
fig_break.update_layout(
    barmode="stack",
    yaxis_title="Points",
    template="plotly_white",
    height=300,
    showlegend=False,
    margin=dict(t=10, b=10),
)
st.plotly_chart(fig_break, use_container_width=True)

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# SECTOR & GEOGRAPHIC CONCENTRATION
# ══════════════════════════════════════════════════════════════════════════════
col_sec, col_geo = st.columns(2)

with col_sec:
    st.subheader("Sector Concentration")
    sector_w = score_data["sector_weights"]
    fig_sec = go.Figure(go.Pie(
        labels=sector_w.index.tolist(),
        values=(sector_w * 100).round(2).tolist(),
        hole=0.4,
        textinfo="label+percent",
        textposition="outside",
        marker=dict(colors=px.colors.qualitative.Set2),
    ))
    fig_sec.update_layout(
        showlegend=False,
        height=340,
        margin=dict(t=20, b=20, l=10, r=10),
    )
    st.plotly_chart(fig_sec, use_container_width=True)

    # Sector table
    df_sec = pd.DataFrame({
        "Weight": sector_w,
        "# Stocks": [
            sum(1 for t in tickers if meta.loc[t, "sector"] == s)
            for s in sector_w.index
        ],
    })
    st.dataframe(
        df_sec.style.format({"Weight": "{:.1%}"}),
        use_container_width=True,
        height=min(60 + len(sector_w) * 35, 300),
    )

with col_geo:
    st.subheader("Geographic Concentration")
    country_w = score_data["country_weights"]
    fig_geo = go.Figure(go.Pie(
        labels=country_w.index.tolist(),
        values=(country_w * 100).round(2).tolist(),
        hole=0.4,
        textinfo="label+percent",
        textposition="outside",
        marker=dict(colors=px.colors.qualitative.Pastel),
    ))
    fig_geo.update_layout(
        showlegend=False,
        height=340,
        margin=dict(t=20, b=20, l=10, r=10),
    )
    st.plotly_chart(fig_geo, use_container_width=True)

    df_geo = pd.DataFrame({
        "Weight": country_w,
        "# Stocks": [
            sum(1 for t in tickers if meta.loc[t, "country"] == c)
            for c in country_w.index
        ],
    })
    st.dataframe(
        df_geo.style.format({"Weight": "{:.1%}"}),
        use_container_width=True,
        height=min(60 + len(country_w) * 35, 300),
    )

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# CORRELATION CLUSTERS
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("Correlation Clusters")
st.caption(
    "Assets reordered by hierarchical clustering — stocks that move together appear adjacent. "
    "Dark red blocks signal concentration risk."
)

if len(tickers) >= 2:
    try:
        ordered = cluster_order(returns[tickers])
        corr_ordered = returns[ordered].corr()
    except Exception:
        ordered = tickers
        corr_ordered = returns[tickers].corr()

    fig_corr = px.imshow(
        corr_ordered,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(
        height=max(350, len(tickers) * 38),
        margin=dict(t=10, b=10, l=10, r=10),
        coloraxis_colorbar=dict(title="ρ"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    # Highest-correlation pairs
    corr_mat = returns[tickers].corr()
    pairs = []
    for i, a in enumerate(tickers):
        for j, b in enumerate(tickers):
            if j <= i:
                continue
            pairs.append({"Asset A": a, "Asset B": b, "Correlation": corr_mat.loc[a, b]})
    df_pairs = (
        pd.DataFrame(pairs)
        .sort_values("Correlation", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )
    col_high, col_low = st.columns(2)
    with col_high:
        st.markdown("**Most correlated pairs** (concentration risk)")
        st.dataframe(
            df_pairs.head(5).style.format({"Correlation": "{:.3f}"}),
            use_container_width=True, hide_index=True,
        )
    with col_low:
        st.markdown("**Least correlated pairs** (diversification benefit)")
        st.dataframe(
            df_pairs.tail(5).iloc[::-1].style.format({"Correlation": "{:.3f}"}),
            use_container_width=True, hide_index=True,
        )

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
# CONCENTRATION RISK TABLE
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("Position Concentration")

top_n = min(len(tickers), 10)
top_holdings = tw.sort_values(ascending=False).head(top_n)
cumulative = top_holdings.cumsum()

fig_conc = go.Figure()
fig_conc.add_trace(go.Bar(
    x=top_holdings.index.tolist(),
    y=(top_holdings.values * 100).round(2).tolist(),
    name="Weight",
    marker_color="#2563EB",
    yaxis="y1",
))
fig_conc.add_trace(go.Scatter(
    x=cumulative.index.tolist(),
    y=(cumulative.values * 100).round(2).tolist(),
    name="Cumulative",
    mode="lines+markers",
    line=dict(color="#DC2626", width=2),
    yaxis="y2",
))
fig_conc.update_layout(
    xaxis_title="Ticker",
    yaxis=dict(title="Weight (%)", ticksuffix="%"),
    yaxis2=dict(title="Cumulative (%)", overlaying="y", side="right", ticksuffix="%", range=[0, 105]),
    template="plotly_white",
    height=320,
    hovermode="x unified",
    legend=dict(orientation="h", y=1.08, x=1, xanchor="right"),
    margin=dict(t=30, b=20),
)
st.plotly_chart(fig_conc, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("Insights")

insights = []

# Weight concentration
if score_data["normalized_hhi"] > 0.5:
    biggest = tw.idxmax()
    insights.append(
        f"**High weight concentration**: {biggest} holds {tw[biggest]:.1%} of the portfolio. "
        f"Consider trimming or adding more positions to reduce single-stock risk."
    )

# Sector
if score_data["n_sectors"] <= 2:
    top_sec = score_data["sector_weights"].index[0]
    insights.append(
        f"**Sector concentration**: {score_data['n_sectors']} sector(s) detected — "
        f"{top_sec} dominates at {score_data['sector_weights'].iloc[0]:.1%}. "
        f"Adding exposure to other sectors would improve resilience."
    )

# Geographic
if score_data["n_countries"] <= 2 and score_data["country_weights"].iloc[0] > 0.8:
    top_ctry = score_data["country_weights"].index[0]
    insights.append(
        f"**Geographic concentration**: {score_data['country_weights'].iloc[0]:.0%} of "
        f"the portfolio is in {top_ctry}. International diversification could reduce country risk."
    )

# Correlation
if score_data["avg_correlation"] > 0.7:
    insights.append(
        f"**High average correlation** ({score_data['avg_correlation']:.2f}): the stocks in this "
        f"portfolio tend to move together. Mixing in uncorrelated assets (e.g. bonds, commodities, "
        f"international stocks) would improve the correlation score."
    )

# Effective N
eff_ratio = score_data["effective_n"] / len(tickers)
if eff_ratio < 0.5:
    insights.append(
        f"**Low effective asset count**: despite {len(tickers)} holdings, the portfolio behaves "
        f"like only {score_data['effective_n']:.1f} independent positions due to weight imbalance "
        f"and/or high correlations."
    )

if not insights:
    st.success(
        f"This portfolio scores **{score} / 100** — the diversification across weights, "
        f"sectors, geography, and correlations is strong. No major concentration risks detected."
    )
else:
    for msg in insights:
        st.warning(msg)
