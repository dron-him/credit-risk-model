import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import norm

st.set_page_config(page_title="Advanced Vasicek Credit Risk Model", layout="wide")

st.title("📊 Advanced Vasicek Credit Risk Model (Single & Multi-Factor)")
st.markdown("Built for Professional Credit Risk Modeling & Interview Excellence")

# ------------------------------
# Sidebar
# ------------------------------
st.sidebar.header("Model Settings")

num_obligors = st.sidebar.number_input("Number of Obligors", 100, 10000, 1000)
pd_input = st.sidebar.slider("Probability of Default (PD)", 0.001, 0.20, 0.05)
lgd = st.sidebar.slider("Loss Given Default (LGD)", 0.1, 1.0, 0.45)
ead = st.sidebar.number_input("Exposure at Default (EAD)", 100000, 10000000, 1000000)
rho = st.sidebar.slider("Asset Correlation (ρ)", 0.01, 0.9, 0.2)
simulations = st.sidebar.slider("Monte Carlo Simulations", 1000, 20000, 5000)

model_type = st.sidebar.selectbox("Model Type", ["Single Factor", "Multi Factor"])

# ------------------------------
# Tabs
# ------------------------------
tab1, tab2, tab3 = st.tabs(["📥 Inputs", "📊 Simulation Results", "📈 Risk Metrics"])

with tab1:
    st.subheader("Model Parameters")
    st.write({
        "Number of Obligors": num_obligors,
        "PD": pd_input,
        "LGD": lgd,
        "EAD": ead,
        "Correlation": rho,
        "Simulations": simulations
    })

# ------------------------------
# Simulation
# ------------------------------

threshold = norm.ppf(pd_input)
losses = []

if model_type == "Single Factor":
    Z = np.random.normal(0, 1, simulations)

    for z in Z:
        asset_returns = np.sqrt(rho) * z + np.sqrt(1 - rho) * np.random.normal(0, 1, num_obligors)
        defaults = asset_returns < threshold
        portfolio_loss = np.sum(defaults) * lgd * ead
        losses.append(portfolio_loss)

else:
    beta1 = st.sidebar.slider("GDP Factor Loading", 0.0, 1.0, 0.4)
    beta2 = st.sidebar.slider("Interest Rate Factor Loading", 0.0, 1.0, 0.3)
    beta3 = st.sidebar.slider("Inflation Factor Loading", 0.0, 1.0, 0.2)

    factor_variance = beta1**2 + beta2**2 + beta3**2
    residual = np.sqrt(1 - factor_variance)

    F1 = np.random.normal(0, 1, simulations)
    F2 = np.random.normal(0, 1, simulations)
    F3 = np.random.normal(0, 1, simulations)

    for i in range(simulations):
        systematic = beta1*F1[i] + beta2*F2[i] + beta3*F3[i]
        asset_returns = systematic + residual * np.random.normal(0, 1, num_obligors)
        defaults = asset_returns < threshold
        portfolio_loss = np.sum(defaults) * lgd * ead
        losses.append(portfolio_loss)

losses = np.array(losses)

# ------------------------------
# Risk Metrics
# ------------------------------
expected_loss = pd_input * lgd * ead * num_obligors
unexpected_loss = np.std(losses)
var_99 = np.percentile(losses, 99)
var_95 = np.percentile(losses, 95)

# ------------------------------
# Charts
# ------------------------------
with tab2:
    st.subheader("Loss Distribution")

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=losses,
        nbinsx=50,
        name="Loss Distribution"
    ))

    fig.add_vline(x=expected_loss, line_color="green", annotation_text="Expected Loss")
    fig.add_vline(x=var_99, line_color="red", annotation_text="99% VaR")

    fig.update_layout(
        title="Portfolio Loss Distribution",
        xaxis_title="Loss",
        yaxis_title="Frequency"
    )

    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Risk Metrics Summary")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Expected Loss", f"{expected_loss:,.0f}")
    col2.metric("Unexpected Loss (Std Dev)", f"{unexpected_loss:,.0f}")
    col3.metric("95% VaR", f"{var_95:,.0f}")
    col4.metric("99% VaR", f"{var_99:,.0f}")

    st.markdown("""
    ### Interpretation:
    - **Expected Loss (EL)** → Average predicted credit loss.
    - **Unexpected Loss (UL)** → Portfolio volatility.
    - **VaR 99%** → Capital needed under extreme stress.
    """)

st.success("Model Execution Complete ✔")