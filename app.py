import streamlit as st

st.set_page_config(
    page_title="PL Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

pg = st.navigation([
    st.Page("pages/01_Investment_Portfolio.py", title="Investment Portfolio", icon="📊"),
    st.Page("pages/02_Stress_Testing.py", title="Stress Testing", icon="⚠️"),
    st.Page("pages/03_Diversification.py", title="Diversification", icon="🔀"),
])
pg.run()
