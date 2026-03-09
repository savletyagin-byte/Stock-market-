#!/usr/bin/env python3
"""Premium Streamlit interface for the advanced market analysis engine."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

import altair as alt
import pandas as pd
import streamlit as st

from market_analysis_tool import build_report


st.set_page_config(page_title="Quant Market Workbench", page_icon="📊", layout="wide")


def inject_styles() -> None:
    st.markdown(
        """
        <style>
            .block-container {padding-top: 1.2rem;}
            .card {
                background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
                padding: 1rem;
                border-radius: 14px;
                border: 1px solid rgba(255,255,255,0.1);
                margin-bottom: 0.75rem;
            }
            .card h4, .card p {margin: 0; color: #f8fafc;}
            .subtle {color: #cbd5e1; font-size: 0.85rem;}
            .stTabs [data-baseweb="tab-list"] {gap: 0.5rem;}
            .stTabs [data-baseweb="tab"] {
                border-radius: 0.6rem;
                padding: 0.3rem 0.8rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def default_presets() -> Dict[str, Dict[str, Any]]:
    return {
        "Balanced": {
            "period": "10y",
            "interval": "1d",
            "mc_paths": 5000,
            "mc_days": 60,
            "stress_days": 20,
            "stochastic_paths": 5000,
            "stochastic_days": 60,
        },
        "Fast Exploratory": {
            "period": "5y",
            "interval": "1d",
            "mc_paths": 1000,
            "mc_days": 30,
            "stress_days": 10,
            "stochastic_paths": 1000,
            "stochastic_days": 30,
        },
        "Deep Research": {
            "period": "max",
            "interval": "1d",
            "mc_paths": 15000,
            "mc_days": 120,
            "stress_days": 30,
            "stochastic_paths": 15000,
            "stochastic_days": 120,
        },
    }


def render_summary_cards(report: Dict[str, Any]) -> None:
    f5 = report["forecast"].get("h5", {})
    cols = st.columns(5)
    inv = report.get("investment_score", {"score": 0, "grade": "N/A"})
    cards = [
        ("Ticker", report["ticker"], "Asset analyzed"),
        ("Regime", report["regime"]["name"], "Detected market state"),
        ("Latest Close", f"{report['latest_close']:.2f}", "Most recent close price"),
        (
            "5D Signal",
            f5.get("signal", "N/A"),
            f"Return: {f5.get('expected_return', 0):.2%} | Conf: {f5.get('confidence', 0):.2%}",
        ),
        (
            "Investment Grade",
            f"{inv.get('grade', 'N/A')} ({inv.get('score', 0):.1f})",
            "Composite opportunity score (0-100)",
        ),
    ]
    for col, (title, value, subtitle) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="card">
                    <h4>{title}</h4>
                    <p style="font-size:1.35rem;font-weight:700;">{value}</p>
                    <p class="subtle">{subtitle}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def build_forecast_chart(forecast_df: pd.DataFrame) -> alt.Chart:
    melted = forecast_df.reset_index(names="horizon_label")[["horizon_label", "expected_return", "confidence", "direction_prob_up"]]
    melted = melted.melt(id_vars=["horizon_label"], var_name="metric", value_name="value")
    return (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("horizon_label:N", title="Forecast Horizon"),
            y=alt.Y("value:Q", title="Value"),
            color=alt.Color("metric:N", title="Metric"),
            xOffset="metric:N",
            tooltip=["horizon_label", "metric", alt.Tooltip("value:Q", format=".4f")],
        )
        .properties(height=320)
    )


def run_analysis(config: Dict[str, Any], uploaded_file) -> Dict[str, Any]:
    csv_path: Path | None = None
    temp_file = None
    try:
        if uploaded_file is not None:
            temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
            temp_file.write(uploaded_file.getbuffer())
            temp_file.flush()
            csv_path = Path(temp_file.name)

        report = build_report(
            ticker=config["ticker"],
            period=config["period"],
            interval=config["interval"],
            input_csv=csv_path,
            out=None,
            mc_paths=config["mc_paths"],
            mc_days=config["mc_days"],
            stress_days=config["stress_days"],
            stochastic_paths=config["stochastic_paths"],
            stochastic_days=config["stochastic_days"],
            benchmark_ticker=config.get("benchmark_ticker", "SPY"),
            watchlist=config.get("watchlist"),
        )
        return report
    finally:
        if temp_file is not None:
            tmp_name = temp_file.name
            temp_file.close()
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)


def main() -> None:
    inject_styles()
    st.title("📊 Quant Market Workbench")
    st.caption("High-end interface for forecasting, backtesting, risk diagnostics, and stochastic scenario analysis.")

    presets = default_presets()

    with st.sidebar:
        st.header("Configuration")
        ticker = st.text_input("Ticker", value="AAPL").strip().upper()
        preset_name = st.selectbox("Preset", list(presets.keys()), index=0)
        p = presets[preset_name]

        period = st.selectbox("History Period", ["1y", "2y", "5y", "10y", "max"], index=["1y", "2y", "5y", "10y", "max"].index(p["period"]))
        interval = st.selectbox("Bar Interval", ["1d", "1h"], index=["1d", "1h"].index(p["interval"]))

        st.markdown("### Simulation Controls")
        mc_paths = st.slider("Monte Carlo paths", 500, 20000, p["mc_paths"], 500)
        mc_days = st.slider("Monte Carlo horizon (days)", 5, 252, p["mc_days"])
        stress_days = st.slider("Stress horizon (days)", 5, 60, p["stress_days"])
        stochastic_paths = st.slider("Stochastic paths", 500, 20000, p["stochastic_paths"], 500)
        stochastic_days = st.slider("Stochastic horizon (days)", 5, 252, p["stochastic_days"])

        st.markdown("### Data Input")
        uploaded = st.file_uploader("Optional OHLCV CSV", type=["csv"], help="If provided, runs fully offline using this dataset.")
        benchmark = st.text_input("Benchmark ticker", value="SPY").strip().upper()
        watchlist = st.text_area("Watchlist (comma-separated)", value="AAPL,MSFT,NVDA,AMZN,GOOGL,META")
        run = st.button("🚀 Run Full Analysis", use_container_width=True, type="primary")

        st.markdown("---")
        st.caption("Tip: Start with Fast Exploratory preset, then move to Deep Research.")

    if "history" not in st.session_state:
        st.session_state.history = []

    if run:
        if not ticker:
            st.error("Ticker is required.")
            st.stop()

        config = {
            "ticker": ticker,
            "period": period,
            "interval": interval,
            "mc_paths": mc_paths,
            "mc_days": mc_days,
            "stress_days": stress_days,
            "stochastic_paths": stochastic_paths,
            "stochastic_days": stochastic_days,
            "benchmark_ticker": benchmark or "SPY",
            "watchlist": watchlist,
        }

        with st.spinner("Running analysis engine..."):
            try:
                report = run_analysis(config, uploaded)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                st.stop()

        st.session_state.history.append(
            {
                "timestamp": report["generated_at"],
                "ticker": report["ticker"],
                "regime": report["regime"]["name"],
                "h5_signal": report["forecast"]["h5"]["signal"],
                "h5_return": report["forecast"]["h5"]["expected_return"],
            }
        )

        render_summary_cards(report)

        tabs = st.tabs([
            "📈 Forecast",
            "🧪 Backtest",
            "⚠️ Risk",
            "🎲 Simulations",
            "🧬 Features",
            "📊 Relative & Watchlist",
            "🗂️ Report & History",
        ])

        forecast_df = pd.DataFrame(report["forecast"]).T

        with tabs[0]:
            st.subheader("Forecast Matrix")
            view = forecast_df[["horizon_days", "expected_return", "expected_price", "direction_prob_up", "confidence", "signal"]]
            st.dataframe(view, use_container_width=True)
            st.altair_chart(build_forecast_chart(view), use_container_width=True)

        with tabs[1]:
            st.subheader("Backtest by Horizon")
            backtest_df = pd.DataFrame(report["backtest"]).T
            st.dataframe(backtest_df, use_container_width=True)

            perf_chart = (
                alt.Chart(backtest_df.reset_index(names="horizon"))
                .mark_line(point=True)
                .encode(
                    x="horizon:N",
                    y=alt.Y("annual_return:Q", title="Annual Return"),
                    tooltip=["horizon", alt.Tooltip("annual_return:Q", format=".4f"), alt.Tooltip("sharpe:Q", format=".3f")],
                )
                .properties(height=300)
            )
            st.altair_chart(perf_chart, use_container_width=True)

        with tabs[2]:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Risk Metrics")
                st.json(report["risk"])
            with c2:
                st.subheader("Regime Diagnostics")
                st.json(report["regime"])

        with tabs[3]:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.subheader("Monte Carlo")
                st.json(report["monte_carlo"])
            with c2:
                st.subheader("Stochastic Modeling")
                st.json(report["stochastic_modeling"])
            with c3:
                st.subheader("Stress Test")
                st.json(report["stress_test"])

        with tabs[4]:
            st.subheader("Top Feature Importance (5D)")
            feat = pd.Series(report["feature_importance_top_5d"], name="importance").sort_values(ascending=True)
            st.bar_chart(feat)

        with tabs[5]:
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Benchmark Analytics")
                st.json(report.get("benchmark", {}))
            with c2:
                st.subheader("Watchlist Ranking")
                rank = report.get("watchlist_ranking", [])
                if rank:
                    rdf = pd.DataFrame(rank)
                    st.dataframe(rdf, use_container_width=True)
                    st.bar_chart(rdf.set_index("ticker")["score"])
                else:
                    st.info("No watchlist ranking available (likely network/data limitation).")

        with tabs[6]:
            st.subheader("Report Export")
            raw = json.dumps(report, indent=2)
            st.download_button(
                "Download JSON Report",
                data=raw,
                file_name=f"{ticker.lower()}_analysis_report.json",
                mime="application/json",
                type="primary",
            )
            with st.expander("Show raw JSON"):
                st.code(raw, language="json")

            st.subheader("Run History (this session)")
            if st.session_state.history:
                hist_df = pd.DataFrame(st.session_state.history)
                st.dataframe(hist_df, use_container_width=True)
            else:
                st.info("No runs yet.")
    else:
        st.info("Configure parameters in the left sidebar and click **Run Full Analysis**.")


if __name__ == "__main__":
    main()
