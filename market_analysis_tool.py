#!/usr/bin/env python3
"""Next-generation market analysis and prediction engine.

Highlights:
- Multi-horizon return forecasting (1D/5D/10D)
- Probabilistic direction prediction via classification ensemble
- Dynamic model weighting from walk-forward cross-validation
- Rich factor engineering (momentum, trend, volatility, volume, microstructure)
- Regime detection + confidence adjustment
- Strategy backtest with transaction costs and risk-adjusted metrics
- Stress tests and Monte Carlo distribution forecasting
- Stochastic modeling (GBM, OU mean-reversion, jump diffusion)
- JSON report output suitable for automation pipelines
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


@dataclass
class HorizonForecast:
    horizon_days: int
    expected_return: float
    expected_price: float
    confidence: float
    direction_prob_up: float


@dataclass
class TrainArtifacts:
    scaler: StandardScaler
    regressors: Dict[str, object]
    classifiers: Dict[str, object]
    reg_weights: Dict[str, float]
    clf_weights: Dict[str, float]
    cv_metrics: Dict[str, Dict[str, float]]
    feature_columns: List[str]


class AdvancedMarketAnalyzer:
    def __init__(self, ticker: str, period: str = "10y", interval: str = "1d") -> None:
        self.ticker = ticker.upper()
        self.period = period
        self.interval = interval
        self.df: pd.DataFrame | None = None

    # ------------------------------ Data Layer ------------------------------
    def load_data(self, csv_path: Path | None = None) -> pd.DataFrame:
        if csv_path:
            df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
        else:
            df = yf.download(
                self.ticker,
                period=self.period,
                interval=self.interval,
                auto_adjust=True,
                progress=False,
            )

        if df.empty:
            raise ValueError(f"No data returned for ticker {self.ticker}.")

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        required = {"Open", "High", "Low", "Close", "Volume"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        df = df.sort_index().dropna().copy()
        if len(df) < 320:
            raise ValueError("Not enough history. Provide at least ~320 rows for stable advanced metrics.")

        self.df = df
        return df

    # ----------------------------- Feature Layer ----------------------------
    def engineer_features(self) -> pd.DataFrame:
        if self.df is None:
            raise RuntimeError("Load data before engineering features.")

        df = self.df.copy()

        # Returns
        df["ret_1"] = df["Close"].pct_change(1)
        df["ret_2"] = df["Close"].pct_change(2)
        df["ret_5"] = df["Close"].pct_change(5)
        df["ret_10"] = df["Close"].pct_change(10)
        df["ret_21"] = df["Close"].pct_change(21)

        # Trend and moving average structure
        for w in (5, 10, 20, 50, 100, 200):
            df[f"sma_{w}"] = df["Close"].rolling(w).mean()
            df[f"ema_{w}"] = df["Close"].ewm(span=w, adjust=False).mean()

        df["sma_20_50_spread"] = df["sma_20"] / df["sma_50"] - 1
        df["sma_50_200_spread"] = df["sma_50"] / df["sma_200"] - 1
        df["price_vs_sma20"] = df["Close"] / df["sma_20"] - 1
        df["price_vs_sma50"] = df["Close"] / df["sma_50"] - 1
        df["price_vs_sma200"] = df["Close"] / df["sma_200"] - 1

        # Oscillators
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = -delta.clip(upper=0).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        df["rsi_14"] = 100 - (100 / (1 + rs))

        ema12 = df["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df["Close"].ewm(span=26, adjust=False).mean()
        df["macd"] = ema12 - ema26
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]

        # Volatility factors
        for w in (10, 21, 63):
            df[f"vol_{w}"] = df["ret_1"].rolling(w).std() * np.sqrt(252)

        df["atr_14"] = self._atr(df, 14)
        df["atr_pct"] = df["atr_14"] / df["Close"]

        bb_mid = df["Close"].rolling(20).mean()
        bb_std = df["Close"].rolling(20).std()
        df["bb_upper"] = bb_mid + 2 * bb_std
        df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mid
        df["bb_pos"] = (df["Close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])

        # Volume and flow
        df["vol_z_20"] = (df["Volume"] - df["Volume"].rolling(20).mean()) / df["Volume"].rolling(20).std()
        df["vol_z_60"] = (df["Volume"] - df["Volume"].rolling(60).mean()) / df["Volume"].rolling(60).std()
        df["obv"] = (np.sign(df["Close"].diff()).fillna(0) * df["Volume"]).cumsum()
        df["obv_slope_10"] = df["obv"].diff(10)

        # Candle microstructure proxies
        rng = (df["High"] - df["Low"]).replace(0, np.nan)
        df["close_loc"] = (df["Close"] - df["Low"]) / rng
        df["body_pct"] = (df["Close"] - df["Open"]).abs() / rng
        df["gap_pct"] = (df["Open"] - df["Close"].shift(1)) / df["Close"].shift(1)

        # Targets
        for h in (1, 5, 10):
            df[f"target_ret_{h}"] = df["Close"].shift(-h) / df["Close"] - 1
            df[f"target_up_{h}"] = (df[f"target_ret_{h}"] > 0).astype(int)

        self.df = df.dropna().copy()
        return self.df

    @staticmethod
    def _atr(df: pd.DataFrame, period: int) -> pd.Series:
        high_low = df["High"] - df["Low"]
        high_close = (df["High"] - df["Close"].shift()).abs()
        low_close = (df["Low"] - df["Close"].shift()).abs()
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return tr.rolling(period).mean()

    # ----------------------------- Modeling Layer ---------------------------
    def _feature_columns(self) -> List[str]:
        return [
            "ret_1", "ret_2", "ret_5", "ret_10", "ret_21",
            "sma_20_50_spread", "sma_50_200_spread",
            "price_vs_sma20", "price_vs_sma50", "price_vs_sma200",
            "rsi_14", "macd", "macd_hist",
            "vol_10", "vol_21", "vol_63", "atr_pct", "bb_width", "bb_pos",
            "vol_z_20", "vol_z_60", "obv_slope_10",
            "close_loc", "body_pct", "gap_pct",
        ]

    def _build_regressors(self) -> Dict[str, object]:
        return {
            "ridge": Ridge(alpha=2.0),
            "rf": RandomForestRegressor(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
            "gbr": GradientBoostingRegressor(random_state=42),
            "etr": ExtraTreesRegressor(
                n_estimators=500,
                max_depth=10,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
            ),
        }

    def _build_classifiers(self) -> Dict[str, object]:
        return {
            "logit": LogisticRegression(max_iter=1500, C=0.7),
            "rf_clf": RandomForestClassifier(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
        }

    @staticmethod
    def _normalize_weights(score_map: Dict[str, float], floor: float = 1e-9) -> Dict[str, float]:
        clean = {k: max(v, floor) for k, v in score_map.items()}
        total = float(sum(clean.values()))
        return {k: v / total for k, v in clean.items()}

    def train(self, horizon: int) -> TrainArtifacts:
        if self.df is None:
            raise RuntimeError("No features available. Run engineer_features first.")

        if horizon not in (1, 5, 10):
            raise ValueError("Horizon must be one of: 1, 5, 10")

        df = self.df.copy()
        feature_cols = self._feature_columns()
        X = df[feature_cols].values
        y_reg = df[f"target_ret_{horizon}"].values
        y_cls = df[f"target_up_{horizon}"].values

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        regressors = self._build_regressors()
        classifiers = self._build_classifiers()

        # Walk-forward CV
        tscv = TimeSeriesSplit(n_splits=6)

        reg_fold_stats = {name: [] for name in regressors}
        clf_fold_stats = {name: [] for name in classifiers}
        ensemble_reg_rmse: List[float] = []
        ensemble_clf_f1: List[float] = []

        for train_idx, test_idx in tscv.split(Xs):
            X_train, X_test = Xs[train_idx], Xs[test_idx]
            yr_train, yr_test = y_reg[train_idx], y_reg[test_idx]
            yc_train, yc_test = y_cls[train_idx], y_cls[test_idx]

            fold_reg_preds: Dict[str, np.ndarray] = {}
            fold_clf_probs: Dict[str, np.ndarray] = {}

            for name, model in regressors.items():
                model.fit(X_train, yr_train)
                pred = model.predict(X_test)
                fold_reg_preds[name] = pred
                reg_fold_stats[name].append({
                    "rmse": float(np.sqrt(mean_squared_error(yr_test, pred))),
                    "mae": float(mean_absolute_error(yr_test, pred)),
                    "r2": float(r2_score(yr_test, pred)),
                })

            for name, model in classifiers.items():
                model.fit(X_train, yc_train)
                prob = model.predict_proba(X_test)[:, 1]
                pred = (prob >= 0.5).astype(int)
                fold_clf_probs[name] = prob
                clf_fold_stats[name].append({
                    "accuracy": float(accuracy_score(yc_test, pred)),
                    "precision": float(precision_score(yc_test, pred, zero_division=0)),
                    "recall": float(recall_score(yc_test, pred, zero_division=0)),
                    "f1": float(f1_score(yc_test, pred, zero_division=0)),
                })

            reg_weights_fold = self._normalize_weights(
                {name: 1.0 / (stats[-1]["rmse"] + 1e-8) for name, stats in reg_fold_stats.items()}
            )
            reg_ens = sum(fold_reg_preds[name] * reg_weights_fold[name] for name in regressors)
            ensemble_reg_rmse.append(float(np.sqrt(mean_squared_error(yr_test, reg_ens))))

            clf_weights_fold = self._normalize_weights(
                {name: stats[-1]["f1"] + 1e-4 for name, stats in clf_fold_stats.items()}
            )
            clf_ens_prob = sum(fold_clf_probs[name] * clf_weights_fold[name] for name in classifiers)
            clf_ens_pred = (clf_ens_prob >= 0.5).astype(int)
            ensemble_clf_f1.append(float(f1_score(yc_test, clf_ens_pred, zero_division=0)))

        # aggregate model scores and derive production weights
        reg_avg_rmse = {name: float(np.mean([x["rmse"] for x in stats])) for name, stats in reg_fold_stats.items()}
        clf_avg_f1 = {name: float(np.mean([x["f1"] for x in stats])) for name, stats in clf_fold_stats.items()}

        reg_weights = self._normalize_weights({name: 1.0 / (rmse + 1e-8) for name, rmse in reg_avg_rmse.items()})
        clf_weights = self._normalize_weights({name: f1 + 1e-4 for name, f1 in clf_avg_f1.items()})

        # fit final models on full data
        for model in regressors.values():
            model.fit(Xs, y_reg)
        for model in classifiers.values():
            model.fit(Xs, y_cls)

        cv_metrics = {
            "regressors": {
                name: {
                    "rmse": float(np.mean([x["rmse"] for x in stats])),
                    "mae": float(np.mean([x["mae"] for x in stats])),
                    "r2": float(np.mean([x["r2"] for x in stats])),
                }
                for name, stats in reg_fold_stats.items()
            },
            "classifiers": {
                name: {
                    "accuracy": float(np.mean([x["accuracy"] for x in stats])),
                    "precision": float(np.mean([x["precision"] for x in stats])),
                    "recall": float(np.mean([x["recall"] for x in stats])),
                    "f1": float(np.mean([x["f1"] for x in stats])),
                }
                for name, stats in clf_fold_stats.items()
            },
            "ensemble": {
                "rmse": float(np.mean(ensemble_reg_rmse)),
                "f1": float(np.mean(ensemble_clf_f1)),
            },
        }

        return TrainArtifacts(
            scaler=scaler,
            regressors=regressors,
            classifiers=classifiers,
            reg_weights=reg_weights,
            clf_weights=clf_weights,
            cv_metrics=cv_metrics,
            feature_columns=feature_cols,
        )

    def forecast_horizon(self, artifacts: TrainArtifacts, horizon: int) -> HorizonForecast:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        x_last = self.df[artifacts.feature_columns].iloc[-1:].values
        x_last = artifacts.scaler.transform(x_last)

        reg_preds = {
            name: float(model.predict(x_last)[0]) for name, model in artifacts.regressors.items()
        }
        cls_probs = {
            name: float(model.predict_proba(x_last)[0, 1]) for name, model in artifacts.classifiers.items()
        }

        exp_ret = float(sum(reg_preds[m] * artifacts.reg_weights[m] for m in artifacts.regressors))
        prob_up = float(sum(cls_probs[m] * artifacts.clf_weights[m] for m in artifacts.classifiers))

        latest_close = float(self.df["Close"].iloc[-1])
        expected_price = latest_close * (1 + exp_ret)

        # confidence blends regression stability + classification conviction
        rmse = artifacts.cv_metrics["ensemble"]["rmse"]
        f1 = artifacts.cv_metrics["ensemble"]["f1"]
        rmse_component = max(0.0, 1.0 - min(1.0, rmse * 12))
        prob_component = 2 * abs(prob_up - 0.5)
        confidence = float(0.55 * rmse_component + 0.30 * f1 + 0.15 * prob_component)

        return HorizonForecast(
            horizon_days=horizon,
            expected_return=exp_ret,
            expected_price=expected_price,
            confidence=float(np.clip(confidence, 0, 1)),
            direction_prob_up=prob_up,
        )

    # ---------------------------- Analytics Layer ---------------------------
    def detect_regime(self) -> Dict[str, str | float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        d = self.df.iloc[-1]
        vol_21 = float(d["vol_21"])
        vol_q = float(self.df["vol_21"].quantile(0.75))
        trend = float(d["sma_50_200_spread"])
        momentum = float(d["ret_21"])

        if vol_21 > vol_q and trend < 0:
            name = "risk_off_bear"
        elif vol_21 > vol_q and trend >= 0:
            name = "volatile_bull"
        elif trend > 0 and momentum > 0:
            name = "steady_bull"
        elif trend < 0 and momentum < 0:
            name = "persistent_bear"
        else:
            name = "range_or_transition"

        return {
            "name": name,
            "volatility_21d": vol_21,
            "trend_50_200_spread": trend,
            "momentum_21d": momentum,
        }

    def risk_analytics(self) -> Dict[str, float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        rets = self.df["ret_1"].dropna()
        if len(rets) < 120:
            raise ValueError("Not enough return history for robust risk analytics.")

        var_95 = float(np.percentile(rets, 5))
        var_99 = float(np.percentile(rets, 1))
        cvar_95 = float(rets[rets <= var_95].mean())
        cvar_99 = float(rets[rets <= var_99].mean())

        cum = (1 + rets).cumprod()
        peak = cum.cummax()
        dd = cum / peak - 1

        downside = rets[rets < 0]
        ann_ret = float((1 + rets.mean()) ** 252 - 1)
        ann_vol = float(rets.std() * np.sqrt(252))
        sharpe = float((rets.mean() / rets.std()) * np.sqrt(252)) if rets.std() else 0.0
        sortino = float((rets.mean() / downside.std()) * np.sqrt(252)) if len(downside) > 5 and downside.std() else 0.0
        calmar = float(ann_ret / abs(dd.min())) if dd.min() != 0 else 0.0

        return {
            "var_95": var_95,
            "var_99": var_99,
            "cvar_95": cvar_95,
            "cvar_99": cvar_99,
            "max_drawdown": float(dd.min()),
            "annual_return": ann_ret,
            "annual_volatility": ann_vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "calmar": calmar,
            "skew": float(rets.skew()),
            "kurtosis": float(rets.kurtosis()),
        }

    def monte_carlo(self, paths: int = 10000, days: int = 60, block: int = 5) -> Dict[str, float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        rets = self.df["ret_1"].dropna().values
        s0 = float(self.df["Close"].iloc[-1])

        if len(rets) < block + 2:
            raise ValueError("Not enough data for block bootstrap Monte Carlo.")

        np.random.seed(42)
        blocks_needed = int(np.ceil(days / block))
        sim_final = np.empty(paths)

        for i in range(paths):
            sampled = []
            for _ in range(blocks_needed):
                start = np.random.randint(0, len(rets) - block)
                sampled.extend(rets[start:start + block])
            sampled = np.array(sampled[:days])
            sim_final[i] = s0 * float(np.prod(1 + sampled))

        return {
            "expected": float(np.mean(sim_final)),
            "std": float(np.std(sim_final)),
            "p01": float(np.percentile(sim_final, 1)),
            "p05": float(np.percentile(sim_final, 5)),
            "p50": float(np.percentile(sim_final, 50)),
            "p95": float(np.percentile(sim_final, 95)),
            "p99": float(np.percentile(sim_final, 99)),
            "prob_profit": float(np.mean(sim_final > s0)),
        }


    def stochastic_modeling(self, paths: int = 5000, days: int = 60) -> Dict[str, Dict[str, float]]:
        """Estimate and simulate multiple stochastic processes on price dynamics.

        Models:
        - GBM on log-returns
        - Ornstein-Uhlenbeck (OU) on log-prices
        - Merton-style jump diffusion (simple jump calibration)
        """
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        close = self.df["Close"].astype(float)
        log_p = np.log(close.values)
        log_r = np.diff(log_p)
        s0 = float(close.iloc[-1])

        if len(log_r) < 120:
            raise ValueError("Not enough data for stochastic model calibration.")

        dt = 1.0 / 252.0

        # ----- GBM calibration -----
        mu_hat = float(np.mean(log_r) / dt)
        sigma_hat = float(np.std(log_r, ddof=1) / np.sqrt(dt))

        # ----- OU calibration on log-price (AR(1)-mapping) -----
        x = log_p[:-1]
        y = log_p[1:]
        x_mean = float(np.mean(x))
        y_mean = float(np.mean(y))
        denom = float(np.sum((x - x_mean) ** 2))
        beta = float(np.sum((x - x_mean) * (y - y_mean)) / denom) if denom else 0.999
        alpha = float(y_mean - beta * x_mean)

        beta_c = float(np.clip(beta, 1e-6, 0.999999))
        kappa = float(-np.log(beta_c) / dt)
        theta = float(alpha / (1.0 - beta_c))

        ou_resid = y - (alpha + beta * x)
        sigma_ou = float(np.std(ou_resid, ddof=1) * np.sqrt(2.0 * kappa / max(1e-9, 1.0 - beta_c ** 2)))

        # ----- Jump diffusion calibration -----
        r_mean = float(np.mean(log_r))
        r_std = float(np.std(log_r, ddof=1))
        jump_thr = r_mean + 2.5 * r_std
        jump_mask = np.abs(log_r - r_mean) > (2.5 * r_std)
        jumps = log_r[jump_mask]
        lambda_ann = float((np.mean(jump_mask) / dt))
        jump_mu = float(np.mean(jumps)) if len(jumps) else 0.0
        jump_sigma = float(np.std(jumps, ddof=1)) if len(jumps) > 1 else max(r_std, 1e-8)

        # diffusion-only volatility part (remove jump outliers)
        diff_r = log_r[~jump_mask] if np.any(~jump_mask) else log_r
        sigma_diff = float(np.std(diff_r, ddof=1) / np.sqrt(dt))

        rng = np.random.default_rng(42)

        def _summarize(final_prices: np.ndarray) -> Dict[str, float]:
            return {
                "expected": float(np.mean(final_prices)),
                "std": float(np.std(final_prices)),
                "p05": float(np.percentile(final_prices, 5)),
                "p50": float(np.percentile(final_prices, 50)),
                "p95": float(np.percentile(final_prices, 95)),
                "prob_profit": float(np.mean(final_prices > s0)),
            }

        # ----- Simulate GBM -----
        gbm_z = rng.normal(size=(paths, days))
        gbm_inc = (mu_hat - 0.5 * sigma_hat**2) * dt + sigma_hat * np.sqrt(dt) * gbm_z
        gbm_final = s0 * np.exp(np.sum(gbm_inc, axis=1))

        # ----- Simulate OU in log-space -----
        x_t = np.full(paths, log_p[-1], dtype=float)
        ou_noise_scale = sigma_ou * np.sqrt(dt)
        for _ in range(days):
            z = rng.normal(size=paths)
            x_t = x_t + kappa * (theta - x_t) * dt + ou_noise_scale * z
        ou_final = np.exp(x_t)

        # ----- Simulate Jump Diffusion -----
        jd_log = np.full(paths, np.log(s0), dtype=float)
        p_jump = min(0.95, lambda_ann * dt)
        for _ in range(days):
            z = rng.normal(size=paths)
            diffusion = (mu_hat - 0.5 * sigma_diff**2) * dt + sigma_diff * np.sqrt(dt) * z
            jump_happens = rng.random(paths) < p_jump
            jump_size = rng.normal(jump_mu, jump_sigma, size=paths) * jump_happens
            jd_log = jd_log + diffusion + jump_size
        jd_final = np.exp(jd_log)

        return {
            "calibration": {
                "gbm_mu_ann": mu_hat,
                "gbm_sigma_ann": sigma_hat,
                "ou_kappa": kappa,
                "ou_theta_log_price": theta,
                "ou_sigma": sigma_ou,
                "jump_lambda_ann": lambda_ann,
                "jump_mu": jump_mu,
                "jump_sigma": jump_sigma,
                "jump_threshold": jump_thr,
            },
            "gbm": _summarize(gbm_final),
            "ornstein_uhlenbeck": _summarize(ou_final),
            "jump_diffusion": _summarize(jd_final),
        }

    def stress_test(self, days: int = 20) -> Dict[str, float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        s0 = float(self.df["Close"].iloc[-1])
        sigma = float(self.df["ret_1"].std())

        scenarios = {
            "flash_crash_-3sigma_day1": [(-3.0 * sigma)] + [0.0] * (days - 1),
            "mild_selloff_-1sigma_daily": [-1.0 * sigma] * days,
            "risk_on_+0.8sigma_daily": [0.8 * sigma] * days,
            "whipsaw": [1.4 * sigma if i % 2 == 0 else -1.2 * sigma for i in range(days)],
        }

        out = {}
        for name, path in scenarios.items():
            price = s0
            for r in path:
                price *= 1 + r
            out[name] = float(price)

        return out

    def backtest_signal_strategy(
        self,
        artifacts: TrainArtifacts,
        horizon: int,
        transaction_cost_bps: float = 5,
    ) -> Dict[str, float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        feat = self.df[artifacts.feature_columns]
        Xs = artifacts.scaler.transform(feat.values)

        reg_matrix = np.column_stack([model.predict(Xs) for model in artifacts.regressors.values()])
        reg_w = np.array([artifacts.reg_weights[k] for k in artifacts.regressors.keys()])
        exp_ret = reg_matrix @ reg_w

        clf_matrix = np.column_stack([model.predict_proba(Xs)[:, 1] for model in artifacts.classifiers.values()])
        clf_w = np.array([artifacts.clf_weights[k] for k in artifacts.classifiers.keys()])
        p_up = clf_matrix @ clf_w

        # position sizing by conviction and volatility target
        vol = self.df["vol_21"].replace(0, np.nan).bfill().ffill()
        target_ann_vol = 0.16
        vol_scale = np.clip(target_ann_vol / vol.values, 0.25, 2.0)

        raw_signal = np.where((exp_ret > 0.002) & (p_up > 0.53), 1, np.where((exp_ret < -0.002) & (p_up < 0.47), -1, 0))
        position = raw_signal * np.clip(2 * np.abs(p_up - 0.5), 0.2, 1.0) * vol_scale

        next_ret = self.df["ret_1"].shift(-1).fillna(0).values
        gross = position * next_ret

        turnover = np.abs(np.diff(position, prepend=0))
        tc = turnover * (transaction_cost_bps / 10000.0)
        net = gross - tc

        eq = np.cumprod(1 + net)
        ann_ret = float(eq[-1] ** (252 / max(2, len(eq))) - 1)
        ann_vol = float(np.std(net) * np.sqrt(252))
        sharpe = float((np.mean(net) / np.std(net)) * np.sqrt(252)) if np.std(net) else 0.0

        peak = np.maximum.accumulate(eq)
        dd = eq / peak - 1
        hit = float(np.mean(net > 0))

        return {
            "annual_return": ann_ret,
            "annual_volatility": ann_vol,
            "sharpe": sharpe,
            "max_drawdown": float(dd.min()),
            "hit_rate": hit,
            "avg_turnover": float(np.mean(turnover)),
            "final_equity": float(eq[-1]),
        }

    def feature_importance(self, artifacts: TrainArtifacts) -> Dict[str, float]:
        if self.df is None:
            raise RuntimeError("No dataframe available.")

        # Use tree models where feature_importances_ is available, weighted by model weight.
        importances = {f: 0.0 for f in artifacts.feature_columns}

        for name, model in artifacts.regressors.items():
            if hasattr(model, "feature_importances_"):
                imp = model.feature_importances_
                weight = artifacts.reg_weights.get(name, 0.0)
                for f, v in zip(artifacts.feature_columns, imp):
                    importances[f] += float(v) * weight

        total = sum(importances.values())
        if total > 0:
            importances = {k: v / total for k, v in importances.items()}

        top = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:12])
        return top


def signal_from_forecast(f: HorizonForecast, regime_name: str) -> str:
    conviction = abs(f.expected_return) * f.confidence
    bull_prob = f.direction_prob_up

    if regime_name in {"risk_off_bear", "persistent_bear"}:
        if f.expected_return < -0.015 and bull_prob < 0.42 and conviction > 0.008:
            return "STRONG_SELL"
        if f.expected_return < -0.004 and bull_prob < 0.48:
            return "SELL"
        return "HOLD"

    if f.expected_return > 0.015 and bull_prob > 0.58 and conviction > 0.008:
        return "STRONG_BUY"
    if f.expected_return > 0.004 and bull_prob > 0.52:
        return "BUY"
    if f.expected_return < -0.015 and bull_prob < 0.42 and conviction > 0.008:
        return "STRONG_SELL"
    if f.expected_return < -0.004 and bull_prob < 0.48:
        return "SELL"
    return "HOLD"



def benchmark_analytics(main_df: pd.DataFrame, benchmark_df: pd.DataFrame) -> Dict[str, float]:
    """Compute relative-performance statistics versus benchmark returns."""
    m = main_df["Close"].pct_change().dropna()
    b = benchmark_df["Close"].pct_change().dropna()
    joined = pd.concat([m.rename("asset"), b.rename("benchmark")], axis=1).dropna()
    if len(joined) < 60:
        raise ValueError("Not enough overlap with benchmark for relative analytics.")

    cov = float(np.cov(joined["asset"], joined["benchmark"])[0, 1])
    var_b = float(np.var(joined["benchmark"]))
    beta = cov / var_b if var_b else 0.0
    alpha_daily = float(joined["asset"].mean() - beta * joined["benchmark"].mean())

    tracking_error = float((joined["asset"] - joined["benchmark"]).std() * np.sqrt(252))
    information_ratio = float(((joined["asset"] - joined["benchmark"]).mean() / (joined["asset"] - joined["benchmark"]).std()) * np.sqrt(252)) if (joined["asset"] - joined["benchmark"]).std() else 0.0

    return {
        "beta": float(beta),
        "alpha_annual": float(alpha_daily * 252),
        "tracking_error": tracking_error,
        "information_ratio": information_ratio,
        "correlation": float(joined["asset"].corr(joined["benchmark"])),
        "asset_annual_return": float((1 + joined["asset"].mean()) ** 252 - 1),
        "benchmark_annual_return": float((1 + joined["benchmark"].mean()) ** 252 - 1),
    }


def compute_investment_score(report: Dict) -> Dict[str, float | str]:
    """Create an interpretable 0-100 score from signal, confidence, risk and backtest quality."""
    f5 = report["forecast"]["h5"]
    bt5 = report["backtest"]["h5"]
    risk = report["risk"]

    signal_map = {"STRONG_BUY": 1.0, "BUY": 0.75, "HOLD": 0.5, "SELL": 0.25, "STRONG_SELL": 0.0}
    signal_component = signal_map.get(f5["signal"], 0.5)
    conf_component = float(np.clip(f5["confidence"], 0, 1))
    sharpe_component = float(np.clip((bt5["sharpe"] + 1.0) / 3.0, 0, 1))
    drawdown_component = float(np.clip(1 - min(1, abs(risk["max_drawdown"]) / 0.5), 0, 1))
    mc_component = float(np.clip(report["monte_carlo"].get("prob_profit", 0.5), 0, 1))

    score = 100 * (0.30 * signal_component + 0.20 * conf_component + 0.20 * sharpe_component + 0.15 * drawdown_component + 0.15 * mc_component)

    if score >= 80:
        grade = "A"
    elif score >= 65:
        grade = "B"
    elif score >= 50:
        grade = "C"
    elif score >= 35:
        grade = "D"
    else:
        grade = "F"

    return {"score": float(score), "grade": grade}


def rank_watchlist(tickers: List[str], period: str = "2y", interval: str = "1d") -> List[Dict[str, float | str]]:
    """Lightweight watchlist ranking by risk-adjusted momentum and drawdown resilience."""
    ranked: List[Dict[str, float | str]] = []
    for t in tickers:
        t = t.strip().upper()
        if not t:
            continue
        try:
            df = yf.download(t, period=period, interval=interval, auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty or "Close" not in df.columns:
                continue

            r = df["Close"].pct_change().dropna()
            if len(r) < 120:
                continue
            ann_ret = float((1 + r.mean()) ** 252 - 1)
            ann_vol = float(r.std() * np.sqrt(252))
            sharpe = float((r.mean() / r.std()) * np.sqrt(252)) if r.std() else 0.0

            cum = (1 + r).cumprod()
            dd = float((cum / cum.cummax() - 1).min())
            momentum_63 = float(df["Close"].pct_change(63).iloc[-1])

            score = 100 * (0.45 * np.clip((sharpe + 1) / 3, 0, 1) + 0.35 * np.clip(momentum_63 + 0.5, 0, 1) + 0.20 * np.clip(1 - min(1, abs(dd) / 0.6), 0, 1))

            ranked.append({
                "ticker": t,
                "score": float(score),
                "annual_return": ann_ret,
                "annual_volatility": ann_vol,
                "sharpe": sharpe,
                "max_drawdown": dd,
                "momentum_63d": momentum_63,
            })
        except Exception:
            continue

    ranked.sort(key=lambda x: float(x["score"]), reverse=True)
    return ranked

def build_report(
    ticker: str,
    period: str,
    interval: str,
    input_csv: Path | None,
    out: Path | None,
    mc_paths: int,
    mc_days: int,
    stress_days: int,
    stochastic_paths: int,
    stochastic_days: int,
    benchmark_ticker: str = "SPY",
    watchlist: str | None = None,
) -> Dict:
    analyzer = AdvancedMarketAnalyzer(ticker=ticker, period=period, interval=interval)
    analyzer.load_data(csv_path=input_csv)
    analyzer.engineer_features()

    regime = analyzer.detect_regime()

    horizon_reports = {}
    cv_reports = {}
    backtests = {}
    feature_importance_5d = {}

    for h in (1, 5, 10):
        art = analyzer.train(horizon=h)
        fc = analyzer.forecast_horizon(artifacts=art, horizon=h)
        signal = signal_from_forecast(fc, regime_name=str(regime["name"]))

        horizon_reports[f"h{h}"] = {
            "horizon_days": h,
            "expected_return": fc.expected_return,
            "expected_price": fc.expected_price,
            "direction_prob_up": fc.direction_prob_up,
            "confidence": fc.confidence,
            "signal": signal,
        }
        cv_reports[f"h{h}"] = art.cv_metrics
        backtests[f"h{h}"] = analyzer.backtest_signal_strategy(artifacts=art, horizon=h)

        if h == 5:
            feature_importance_5d = analyzer.feature_importance(art)

    risk = analyzer.risk_analytics()
    mc = analyzer.monte_carlo(paths=mc_paths, days=mc_days, block=5)
    stress = analyzer.stress_test(days=stress_days)
    stochastic = analyzer.stochastic_modeling(paths=stochastic_paths, days=stochastic_days)

    benchmark = {"ticker": benchmark_ticker, "status": "unavailable"}
    if not input_csv:
        try:
            bdf = yf.download(benchmark_ticker, period=period, interval=interval, auto_adjust=True, progress=False)
            if isinstance(bdf.columns, pd.MultiIndex):
                bdf.columns = bdf.columns.get_level_values(0)
            if not bdf.empty and analyzer.df is not None:
                benchmark = {"ticker": benchmark_ticker, "status": "ok", **benchmark_analytics(analyzer.df, bdf)}
        except Exception as exc:
            benchmark = {"ticker": benchmark_ticker, "status": f"error: {exc}"}

    watchlist_ranked = []
    if watchlist:
        candidates = [x.strip() for x in watchlist.split(",") if x.strip()]
        if candidates:
            watchlist_ranked = rank_watchlist(candidates, period="2y", interval="1d")

    latest_close = float(analyzer.df["Close"].iloc[-1]) if analyzer.df is not None else None

    report = {
        "ticker": ticker.upper(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data": {
            "period": period,
            "interval": interval,
            "input_mode": "csv" if input_csv else "yfinance",
            "rows": int(len(analyzer.df)) if analyzer.df is not None else 0,
        },
        "regime": regime,
        "forecast": horizon_reports,
        "cv_metrics": cv_reports,
        "backtest": backtests,
        "risk": risk,
        "monte_carlo": {
            "horizon_days": mc_days,
            **mc,
        },
        "stress_test": {
            "horizon_days": stress_days,
            **stress,
        },
        "stochastic_modeling": {
            "horizon_days": stochastic_days,
            **stochastic,
        },
        "feature_importance_top_5d": feature_importance_5d,
        "benchmark": benchmark,
        "watchlist_ranking": watchlist_ranked,
        "latest_close": latest_close,
    }

    report["investment_score"] = compute_investment_score(report)

    if out:
        out.write_text(json.dumps(report, indent=2))

    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extremely advanced market analysis and stock prediction CLI")
    p.add_argument("ticker", help="Ticker, e.g., AAPL")
    p.add_argument("--period", default="10y", help="History period for yfinance (e.g., 1y, 5y, 10y, max)")
    p.add_argument("--interval", default="1d", help="Bar interval for yfinance (e.g., 1d, 1h)")
    p.add_argument("--input-csv", type=Path, help="Optional offline OHLCV CSV with datetime index + Open/High/Low/Close/Volume")
    p.add_argument("--output", type=Path, help="Optional JSON report output path")
    p.add_argument("--mc-paths", type=int, default=10000, help="Monte Carlo path count")
    p.add_argument("--mc-days", type=int, default=60, help="Monte Carlo horizon in trading days")
    p.add_argument("--stress-days", type=int, default=20, help="Stress test horizon in trading days")
    p.add_argument("--stochastic-paths", type=int, default=5000, help="Simulation paths for stochastic models")
    p.add_argument("--stochastic-days", type=int, default=60, help="Horizon (days) for stochastic model simulations")
    p.add_argument("--benchmark", default="SPY", help="Benchmark ticker for relative analytics (default: SPY)")
    p.add_argument("--watchlist", help="Comma-separated tickers to rank, e.g. AAPL,MSFT,NVDA")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(
        ticker=args.ticker,
        period=args.period,
        interval=args.interval,
        input_csv=args.input_csv,
        out=args.output,
        mc_paths=args.mc_paths,
        mc_days=args.mc_days,
        stress_days=args.stress_days,
        stochastic_paths=args.stochastic_paths,
        stochastic_days=args.stochastic_days,
        benchmark_ticker=args.benchmark,
        watchlist=args.watchlist,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
