from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


class BinanceSpotLiquidityReclaim15m(IStrategy):
    """
    Binance Spot 15m long-only strategy built for standard Freqtrade execution.

    Core idea:
    buy a liquid spot pair only after price rejects a downside liquidity probe,
    reclaims its local accepted-value area, and shows participation strong enough
    to indicate real absorption rather than passive drift.

    The strategy intentionally avoids leverage, shorts, DCA, martingale, grid
    behaviour, intrabar assumptions, and repainting calculations.
    """

    INTERFACE_VERSION = 3

    timeframe = "15m"
    can_short = False
    max_open_trades = 3
    startup_candle_count = 240
    process_only_new_candles = True

    minimal_roi = {"0": 100.0}
    stoploss = -0.10
    trailing_stop = False
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False
    position_adjustment_enable = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    order_time_in_force = {
        "entry": "GTC",
        "exit": "GTC",
    }

    # Indicator windows, all based on closed 15-minute candles.
    value_window = 64
    trend_window = 96
    volatility_window = 64
    compression_window = 12
    volume_window = 96
    probe_lookback = 8
    max_holding_candles = 32

    # Entry thresholds.
    min_quote_volume = 75_000.0
    min_volume_ratio = 1.10
    max_extension_from_reclaim = 0.030
    min_close_location = 0.62
    min_reclaim_strength = 0.20
    max_volatility_pct = 0.075
    min_reward_to_risk = 1.25

    # Risk / allocation controls.
    max_position_risk = 0.025
    wallet_risk_per_trade = 0.008
    max_wallet_exposure_per_trade = 0.34
    volatility_stop_multiplier = 1.30
    profit_r_multiple = 1.60

    plot_config = {
        "main_plot": {
            "blr_value_mid": {"color": "blue"},
            "blr_value_floor": {"color": "orange"},
            "blr_vwap": {"color": "green"},
        },
        "subplots": {
            "quality": {
                "blr_quality_score": {"color": "purple"},
                "blr_volume_ratio": {"color": "gray"},
            }
        },
    }

    def informative_pairs(self) -> List[tuple[str, str]]:
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        df = dataframe
        df["blr_typical"] = (df["high"] + df["low"] + df["close"]) / 3.0
        df["blr_quote_volume"] = df["close"] * df["volume"]

        rolling_volume = df["volume"].rolling(self.trend_window, min_periods=self.trend_window // 2).sum()
        rolling_pv = (df["blr_typical"] * df["volume"]).rolling(
            self.trend_window, min_periods=self.trend_window // 2
        ).sum()
        df["blr_vwap"] = rolling_pv / rolling_volume.replace(0, np.nan)
        df["blr_vwap_slope"] = df["blr_vwap"].pct_change(8)

        df["blr_value_floor"] = df["close"].rolling(
            self.value_window, min_periods=self.value_window // 2
        ).quantile(0.25)
        df["blr_value_mid"] = df["close"].rolling(
            self.value_window, min_periods=self.value_window // 2
        ).median()
        df["blr_value_ceiling"] = df["close"].rolling(
            self.value_window, min_periods=self.value_window // 2
        ).quantile(0.75)

        previous_close = df["close"].shift(1)
        true_range = pd.concat(
            [
                (df["high"] - df["low"]).abs(),
                (df["high"] - previous_close).abs(),
                (df["low"] - previous_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["blr_atr_pct"] = (
            true_range.rolling(self.volatility_window, min_periods=self.volatility_window // 2).mean()
            / df["close"].replace(0, np.nan)
        )

        df["blr_range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
        df["blr_range_median"] = df["blr_range_pct"].rolling(
            self.compression_window, min_periods=self.compression_window // 2
        ).median()
        df["blr_range_baseline"] = df["blr_range_pct"].rolling(
            self.volume_window, min_periods=self.volume_window // 2
        ).quantile(0.45)
        df["blr_compressed"] = (df["blr_range_median"] < df["blr_range_baseline"]).astype(int)

        df["blr_volume_mean"] = df["blr_quote_volume"].rolling(
            self.volume_window, min_periods=self.volume_window // 2
        ).mean()
        df["blr_volume_ratio"] = df["blr_quote_volume"] / df["blr_volume_mean"].replace(0, np.nan)
        df["blr_liquid"] = (df["blr_volume_mean"] >= self.min_quote_volume).astype(int)

        candle_range = (df["high"] - df["low"]).replace(0, np.nan)
        df["blr_close_location"] = ((df["close"] - df["low"]) / candle_range).clip(0.0, 1.0)

        probe_depth = (df["blr_value_floor"] - df["low"]) / df["close"].replace(0, np.nan)
        df["blr_probe"] = (probe_depth > (0.45 * df["blr_atr_pct"])).astype(int)
        df["blr_recent_probe"] = df["blr_probe"].rolling(self.probe_lookback, min_periods=1).max()
        df["blr_reclaim"] = (df["close"] > df["blr_value_floor"]).astype(int)
        df["blr_reclaim_strength"] = (
            (df["close"] - df["blr_value_floor"]) /
            (df["blr_value_mid"] - df["blr_value_floor"]).replace(0, np.nan)
        ).clip(lower=-1.0, upper=3.0)

        df["blr_stop_level"] = df["low"].rolling(self.probe_lookback, min_periods=1).min()
        df["blr_stop_distance"] = ((df["close"] - df["blr_stop_level"]) / df["close"].replace(0, np.nan)).clip(lower=0.0)
        df["blr_target_distance"] = ((df["blr_value_ceiling"] - df["close"]) / df["close"].replace(0, np.nan)).clip(lower=0.0)
        df["blr_reward_to_risk"] = df["blr_target_distance"] / df["blr_stop_distance"].replace(0, np.nan)
        df["blr_extension"] = ((df["close"] - df["blr_value_floor"]) / df["close"].replace(0, np.nan)).clip(lower=0.0)

        participation_score = (df["blr_volume_ratio"].clip(0.0, 2.5) / 2.5) * 0.35
        location_score = df["blr_close_location"].fillna(0.0) * 0.25
        reclaim_score = (df["blr_reclaim_strength"].clip(0.0, 1.5) / 1.5) * 0.25
        compression_score = df["blr_compressed"] * 0.15
        df["blr_quality_score"] = participation_score + location_score + reclaim_score + compression_score

        df["blr_market_ok"] = (
            (df["close"] > df["blr_vwap"])
            | ((df["close"] > df["blr_value_mid"]) & (df["blr_vwap_slope"] > -0.004))
        ).astype(int)

        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""

        entry = (
            (dataframe["blr_liquid"] == 1)
            & (dataframe["blr_market_ok"] == 1)
            & (dataframe["blr_recent_probe"] == 1)
            & (dataframe["blr_reclaim"] == 1)
            & (dataframe["blr_reclaim_strength"] >= self.min_reclaim_strength)
            & (dataframe["blr_volume_ratio"] >= self.min_volume_ratio)
            & (dataframe["blr_close_location"] >= self.min_close_location)
            & (dataframe["blr_atr_pct"] <= self.max_volatility_pct)
            & (dataframe["blr_extension"] <= self.max_extension_from_reclaim)
            & (dataframe["blr_stop_distance"] > 0)
            & (dataframe["blr_stop_distance"] <= self.max_position_risk)
            & (dataframe["blr_reward_to_risk"] >= self.min_reward_to_risk)
            & (dataframe["blr_quality_score"] >= 0.58)
        )

        dataframe.loc[entry, "enter_long"] = 1
        dataframe.loc[entry, "enter_tag"] = (
            "liquidity_reclaim q="
            + dataframe.loc[entry, "blr_quality_score"].round(2).astype(str)
            + " rr="
            + dataframe.loc[entry, "blr_reward_to_risk"].round(2).astype(str)
        )
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_tag"] = ""

        stop_break = dataframe["close"] < dataframe["blr_stop_level"]
        value_failure = (dataframe["close"] < dataframe["blr_value_floor"]) & (dataframe["blr_close_location"] < 0.45)
        target_reached = (dataframe["close"] >= dataframe["blr_value_ceiling"]) & (dataframe["blr_close_location"] < 0.55)
        participation_failure = (dataframe["blr_volume_ratio"] < 0.70) & (dataframe["close"] < dataframe["blr_value_mid"])
        volatility_expansion_down = (dataframe["blr_range_pct"] > 1.8 * dataframe["blr_atr_pct"]) & (dataframe["blr_close_location"] < 0.35)

        exits = stop_break | value_failure | target_reached | participation_failure | volatility_expansion_down
        dataframe.loc[exits, "exit_long"] = 1
        dataframe.loc[stop_break, "exit_tag"] = "stop_level_break"
        dataframe.loc[value_failure, "exit_tag"] = "value_reclaim_failed"
        dataframe.loc[target_reached, "exit_tag"] = "value_ceiling_rejection"
        dataframe.loc[participation_failure, "exit_tag"] = "participation_failure"
        dataframe.loc[volatility_expansion_down, "exit_tag"] = "downside_volatility_expansion"
        return dataframe

    def custom_stake_amount(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_stake: float,
        min_stake: Optional[float],
        max_stake: float,
        leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs: Any,
    ) -> float:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return min(proposed_stake, max_stake)

        last = dataframe.iloc[-1]
        stop_distance = float(last.get("blr_stop_distance", self.max_position_risk))
        stop_distance = max(stop_distance, 0.005)
        quality = float(last.get("blr_quality_score", 0.58))
        quality_multiplier = min(1.15, max(0.75, quality / 0.70))

        risk_sized_stake = max_stake * self.wallet_risk_per_trade / stop_distance
        exposure_cap = max_stake * self.max_wallet_exposure_per_trade
        stake = min(proposed_stake * quality_multiplier, risk_sized_stake, exposure_cap, max_stake)

        if min_stake is not None:
            stake = max(stake, min_stake)
        return float(max(0.0, stake))

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time: datetime,
        entry_tag: Optional[str],
        side: str,
        **kwargs: Any,
    ) -> bool:
        if side != "long":
            return False

        open_longs = [trade for trade in Trade.get_open_trades() if not trade.is_short]
        if len(open_longs) >= self.max_open_trades:
            return False

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return False

        last = dataframe.iloc[-1]
        return bool(
            last.get("blr_liquid", 0) == 1
            and last.get("blr_recent_probe", 0) == 1
            and last.get("blr_reclaim", 0) == 1
            and last.get("blr_stop_distance", 1.0) <= self.max_position_risk
            and last.get("blr_reward_to_risk", 0.0) >= self.min_reward_to_risk
        )

    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs: Any,
    ) -> Optional[str]:
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if dataframe is None or dataframe.empty:
            return None

        last = dataframe.iloc[-1]
        held_candles = int((current_time - trade.open_date_utc).total_seconds() // (15 * 60))
        stop_distance = max(float(last.get("blr_stop_distance", self.max_position_risk)), 0.005)
        r_multiple = current_profit / stop_distance

        if current_rate < float(last.get("blr_stop_level", 0.0)):
            return "custom_stop_level_break"
        if current_profit <= -min(self.max_position_risk, stop_distance * self.volatility_stop_multiplier):
            return "custom_volatility_stop"
        if held_candles >= self.max_holding_candles:
            return "custom_time_stop"
        if r_multiple >= self.profit_r_multiple and float(last.get("blr_close_location", 1.0)) < 0.55:
            return "custom_profit_absorption"
        if current_profit > 0 and float(last.get("blr_volume_ratio", 1.0)) < 0.55 and current_rate < float(last.get("blr_value_mid", current_rate)):
            return "custom_positive_participation_decay"
        return None

    def leverage(
        self,
        pair: str,
        current_time: datetime,
        current_rate: float,
        proposed_leverage: float,
        max_leverage: float,
        entry_tag: Optional[str],
        side: str,
        **kwargs: Any,
    ) -> float:
        return 1.0

    @property
    def protections(self) -> List[Dict[str, Any]]:
        return [
            {
                "method": "CooldownPeriod",
                "stop_duration_candles": 4,
            },
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 48,
                "trade_limit": 3,
                "stop_duration_candles": 12,
                "only_per_pair": False,
            },
            {
                "method": "MaxDrawdown",
                "lookback_period_candles": 96,
                "trade_limit": 6,
                "stop_duration_candles": 16,
                "max_allowed_drawdown": 0.08,
            },
        ]
