import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="PGCB Dashboard", layout="wide")
st.title("⚡ PGCB Generation & Forecast Dashboard")
st.caption("RA Submission - XGBoost Forecast")

df = pd.read_csv("forecast.csv", parse_dates=["timestamp"]).set_index("timestamp")

st.subheader("📊 Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Latest Demand", f"{df['actual'].iloc[-1]:.0f} MW")
c2.metric("Peak Demand", f"{df['actual'].max():.0f} MW")
c3.metric("Avg Demand", f"{df['actual'].mean():.0f} MW")
c4.metric("Best Model MAE", "227 MW")

st.subheader("📈 Forecast vs Actual")
col1, col2 = st.columns(2)
with col1:
    start = st.date_input("Start", df.index.min(), min_value=df.index.min(), max_value=df.index.max())
with col2:
    end = st.date_input("End", df.index.max(), min_value=df.index.min(), max_value=df.index.max())

fsub = df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]

if fsub.empty:
    st.warning("No data in this range.")
else:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fsub.index, y=fsub["actual"], name="Actual Demand", line=dict(color="#1f77b4")))
    fig.add_trace(go.Scatter(x=fsub.index, y=fsub["forecast"], name="XGBoost Forecast", line=dict(color="#2ca02c", dash="dash")))
    
    residuals = fsub["actual"] - fsub["forecast"]
    threshold = 3 * residuals.std()
    anomalies = fsub[abs(residuals) > threshold]
    
    if not anomalies.empty:
        fig.add_trace(go.Scatter(x=anomalies.index, y=anomalies["actual"], mode="markers", 
                                 marker=dict(color="red", size=10, symbol="x"), name="Anomaly"))

    fig.update_layout(height=500, xaxis_title="Date", yaxis_title="Demand (MW)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Avg Error: {abs(fsub['actual'] - fsub['forecast']).mean():.2f} MW | Anomalies: {len(anomalies)}")
