#!/usr/bin/env python3
"""Streamlit interface for the advanced market analysis engine."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from market_analysis_tool import build_report


st.set_page_config(page_title="Market Analysis Workbench", layout="wide")
st.title("📈 Market Analysis Workbench")
st.caption("Interactive interface for forecasting, risk analytics, backtesting, Monte Carlo, and stochastic simulations.")

with st.sidebar:
    st.header("Run Configuration")
    ticker = st.text_input("Ticker", value="AAPL").strip().upper()
    period = st.selectbox("Period", ["1y", "2y", "5y", "10y", "max"], index=3)
    interval = st.selectbox("Interval", ["1d", "1h"], index=0)

    st.markdown("---")
    st.subheader("Simulation")
    mc_paths = st.slider("Monte Carlo paths", 500, 20000, 5000, 500)
    mc_days = st.slider("Monte Carlo horizon (days)", 5, 252, 60)
    stress_days = st.slider("Stress test horizon (days)", 5, 60, 20)
    stochastic_paths = st.slider("Stochastic paths", 500, 20000, 5000, 500)
    stochastic_days = st.slider("Stochastic horizon (days)", 5, 252, 60)

    st.markdown("---")
    uploaded = st.file_uploader("Optional OHLCV CSV (offline mode)", type=["csv"])
    run = st.button("🚀 Run Analysis", type="primary", use_container_width=True)

if run:
    if not ticker:
        st.error("Please provide a ticker symbol.")
        st.stop()

    csv_path: Path | None = None
    temp_file = None
    try:
        if uploaded is not None:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
            temp_file.write(uploaded.getbuffer())
            temp_file.flush()
            csv_path = Path(temp_file.name)

        with st.spinner("Running full analysis pipeline..."):
            report = build_report(
                ticker=ticker,
                period=period,
                interval=interval,
                input_csv=csv_path,
                out=None,
                mc_paths=mc_paths,
                mc_days=mc_days,
                stress_days=stress_days,
                stochastic_paths=stochastic_paths,
                stochastic_days=stochastic_days,
            )

        st.success("Analysis complete")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ticker", report["ticker"])
        c2.metric("Regime", report["regime"]["name"])
        c3.metric("Latest Close", f"{report['latest_close']:.2f}")
        c4.metric("Generated", report["generated_at"])

        st.subheader("Forecast Horizons")
        fdf = pd.DataFrame(report["forecast"]).T
        show = fdf[["horizon_days", "expected_return", "expected_price", "direction_prob_up", "confidence", "signal"]]
        st.dataframe(show, use_container_width=True)

        chart_df = show[["expected_return", "confidence", "direction_prob_up"]]
        st.bar_chart(chart_df)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Risk")
            st.json(report["risk"])

            st.subheader("Monte Carlo")
            st.json(report["monte_carlo"])

            st.subheader("Stress Test")
            st.json(report["stress_test"])

        with col_b:
            st.subheader("Backtest")
            st.json(report["backtest"])

            st.subheader("Stochastic Modeling")
            st.json(report["stochastic_modeling"])

            st.subheader("Top Features (5D Model)")
            st.json(report["feature_importance_top_5d"])

        st.subheader("Raw JSON")
        raw = json.dumps(report, indent=2)
        st.download_button(
            "Download JSON report",
            data=raw,
            file_name=f"{ticker.lower()}_analysis_report.json",
            mime="application/json",
        )
        st.code(raw, language="json")

    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
    finally:
        if temp_file is not None:
            tmp_name = temp_file.name
            temp_file.close()
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
