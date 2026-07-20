from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


class AdaptiveLeagueTop3Spot15m(IStrategy):
    """
    Active Binance Spot 15m strategy with an internal five-sleeve signal league.

    It is designed for practical Freqtrade execution:
    - long only, spot only, no leverage
    - no DCA, no martingale, no grid, no averaging down
    - max 3 open positions
    - closed-candle calculations only

    The internal league scores five independent trade sleeves on every candle and
    only trades when the combined setup quality is strong enough.  In normal
    Freqtrade operation, true portfolio-wide top-10 coin preselection must be
    done by PairList/backtest orchestration; this strategy supplies the per-pair
    score needed for that process and protects live entries with a top-quality
    threshold plus max-open-trades enforcement.
    """

    INTERFACE_VERSION = 3

    timeframe = "15m"
    can_short = False
    max_open_trades = 3
    startup_candle_count = 240
    process_only_new_candles = True

    minimal_roi = {"0": 100.0}
    stoploss = -0.035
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

    # Frequency and risk profile. These defaults target active 15m trading,
    # not low-frequency position holding.
    profit_take = 0.012
    emergency_loss = -0.012
    soft_loss = -0.0075
    max_trade_candles = 20
    min_quality_to_enter = 68.0
    min_liquidity_usdt = 50_000.0
    max_atr_pct = 0.065
    min_expected_rr = 0.95
    wallet_risk_per_trade = 0.006
    max_wallet_share_per_trade = 0.34

    plot_config = {
        "main_plot": {
            "al_vwap": {"color": "green"},
            "al_value_mid": {"color": "blue"},
            "al_value_low": {"color": "orange"},
            "al_value_high": {"color": "orange"},
        },
        "subplots": {
            "league": {
                "al_quality": {"color": "purple"},
                "al_sleeve_count": {"color": "gray"},
            }
        },
    }

    def informative_pairs(self) -> List[tuple[str, str]]:
        return []

    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        if dataframe.empty:
            return dataframe

        df = dataframe
        typical = (df["high"] + df["low"] + df["close"]) / 3.0
        quote_volume = df["close"] * df["volume"]

        df["al_ret_1"] = df["close"].pct_change()
        df["al_ret_4"] = df["close"].pct_change(4)
        df["al_ret_12"] = df["close"].pct_change(12)
        df["al_ret_32"] = df["close"].pct_change(32)

        pv_64 = (typical * df["volume"]).rolling(64, min_periods=32).sum()
        vol_64 = df["volume"].rolling(64, min_periods=32).sum()
        df["al_vwap"] = pv_64 / vol_64.replace(0, np.nan)
        df["al_vwap_slope"] = df["al_vwap"].pct_change(6)

        df["al_value_low"] = df["close"].rolling(64, min_periods=32).quantile(0.25)
        df["al_value_mid"] = df["close"].rolling(64, min_periods=32).median()
        df["al_value_high"] = df["close"].rolling(64, min_periods=32).quantile(0.75)

        prev_close = df["close"].shift(1)
        true_range = pd.concat(
            [
                (df["high"] - df["low"]).abs(),
                (df["high"] - prev_close).abs(),
                (df["low"] - prev_close).abs(),
            ],
            axis=1,
        ).max(axis=1)
        df["al_atr_pct"] = true_range.rolling(48, min_periods=24).mean() / df["close"].replace(0, np.nan)
        df["al_range_pct"] = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)
        df["al_close_pos"] = ((df["close"] - df["low"]) / (df["high"] - df["low"]).replace(0, np.nan)).clip(0.0, 1.0)

        df["al_volume_mean"] = quote_volume.rolling(96, min_periods=48).mean()
        df["al_volume_ratio"] = quote_volume / df["al_volume_mean"].replace(0, np.nan)
        df["al_liquid"] = (df["al_volume_mean"] >= self.min_liquidity_usdt).astype(int)

        df["al_high_24"] = df["high"].rolling(24, min_periods=12).max().shift(1)
        df["al_low_24"] = df["low"].rolling(24, min_periods=12).min().shift(1)
        df["al_high_12"] = df["high"].rolling(12, min_periods=6).max().shift(1)
        df["al_low_12"] = df["low"].rolling(12, min_periods=6).min().shift(1)

        range_median_10 = df["al_range_pct"].rolling(10, min_periods=5).median()
        range_baseline_80 = df["al_range_pct"].rolling(80, min_periods=40).quantile(0.45)
        df["al_compressed"] = (range_median_10 < range_baseline_80).astype(int)

        down_probe = df["low"] < (df["al_value_low"] - 0.35 * df["al_atr_pct"] * df["close"])
        df["al_recent_probe"] = down_probe.rolling(6, min_periods=1).max().astype(int)
        df["al_reclaim"] = ((df["close"] > df["al_value_low"]) & (df["al_close_pos"] > 0.55)).astype(int)

        df["al_trend_health"] = (
            ((df["close"] > df["al_vwap"]).astype(int) * 35.0)
            + ((df["al_vwap_slope"] > -0.002).astype(int) * 20.0)
            + ((df["close"] > df["al_value_mid"]).astype(int) * 25.0)
            + (df["al_ret_12"].clip(-0.03, 0.05).fillna(0.0) / 0.05 * 20.0)
        ).clip(0.0, 100.0)

        df["al_volatility_score"] = (100.0 - (df["al_atr_pct"].fillna(0.05) / self.max_atr_pct * 100.0)).clip(0.0, 100.0)
        df["al_participation_score"] = (df["al_volume_ratio"].clip(0.0, 2.4) / 2.4 * 100.0).fillna(0.0)
        df["al_location_score"] = (df["al_close_pos"].fillna(0.0) * 100.0).clip(0.0, 100.0)

        # Five internal sleeves. Each sleeve has different behaviour so the
        # strategy is not dependent on one fragile pattern.
        df["al_sleeve_reclaim"] = (
            (df["al_recent_probe"] == 1)
            & (df["al_reclaim"] == 1)
            & (df["al_volume_ratio"] > 0.85)
            & (df["al_ret_4"] > -0.012)
        ).astype(int)

        df["al_sleeve_compression_release"] = (
            (df["al_compressed"] == 1)
            & (df["close"] > df["al_high_12"])
            & (df["al_volume_ratio"] > 1.00)
            & (df["al_close_pos"] > 0.58)
        ).astype(int)

        df["al_sleeve_volume_continuation"] = (
            (df["al_ret_4"] > 0.002)
            & (df["al_ret_12"] > -0.006)
            & (df["al_volume_ratio"] > 1.15)
            & (df["close"] > df["al_vwap"])
        ).astype(int)

        df["al_sleeve_value_rotation"] = (
            (df["close"] > df["al_value_mid"])
            & (df["close"].shift(1) <= df["al_value_mid"].shift(1))
            & (df["al_vwap_slope"] > -0.003)
            & (df["al_close_pos"] > 0.55)
        ).astype(int)

        df["al_sleeve_shallow_pullback"] = (
            (df["al_ret_32"] > 0.006)
            & (df["low"] <= df["al_vwap"] * 1.004)
            & (df["close"] > df["al_vwap"])
            & (df["al_close_pos"] > 0.57)
        ).astype(int)

        df["al_sleeve_count"] = (
            df["al_sleeve_reclaim"]
            + df["al_sleeve_compression_release"]
            + df["al_sleeve_volume_continuation"]
            + df["al_sleeve_value_rotation"]
            + df["al_sleeve_shallow_pullback"]
        )

        df["al_recent_sleeve_count"] = df["al_sleeve_count"].rolling(3, min_periods=1).max()
        df["al_stop_level"] = df["low"].rolling(10, min_periods=4).min()
        df["al_stop_distance"] = ((df["close"] - df["al_stop_level"]) / df["close"].replace(0, np.nan)).clip(0.002, 0.08)
        df["al_target_distance"] = np.maximum(self.profit_take, 1.15 * df["al_stop_distance"])
        df["al_expected_rr"] = df["al_target_distance"] / df["al_stop_distance"].replace(0, np.nan)

        df["al_quality"] = (
            0.28 * df["al_trend_health"]
            + 0.18 * df["al_volatility_score"]
            + 0.22 * df["al_participation_score"]
            + 0.17 * df["al_location_score"]
            + 15.0 * df["al_recent_sleeve_count"].clip(0, 3)
        ).clip(0.0, 100.0)

        df["al_market_ok"] = (
            (df["al_liquid"] == 1)
            & (df["al_atr_pct"] <= self.max_atr_pct)
            & (df["al_volume_ratio"] > 0.45)
            & (df["close"] > df["al_low_24"])
        ).astype(int)

        return df

    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["enter_long"] = 0
        dataframe["enter_tag"] = ""

        entry = (
            (dataframe["al_market_ok"] == 1)
            & (dataframe["al_recent_sleeve_count"] >= 1)
            & (dataframe["al_quality"] >= self.min_quality_to_enter)
            & (dataframe["al_expected_rr"] >= self.min_expected_rr)
            & (dataframe["al_stop_distance"] <= self.max_atr_pct)
            & (dataframe["al_close_pos"] >= 0.50)
        )

        dataframe.loc[entry, "enter_long"] = 1
        dataframe.loc[entry, "enter_tag"] = (
            "league q="
            + dataframe.loc[entry, "al_quality"].round(0).astype(int).astype(str)
            + " s="
            + dataframe.loc[entry, "al_recent_sleeve_count"].round(0).astype(int).astype(str)
        )
        return dataframe

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"] = 0
        dataframe["exit_tag"] = ""

        stop_break = dataframe["close"] < dataframe["al_stop_level"]
        target_reached = dataframe["close"] >= dataframe["close"].shift(1) * (1.0 + self.profit_take)
        quality_failure = (dataframe["al_quality"] < 45.0) & (dataframe["close"] < dataframe["al_value_mid"])
        failed_breakout = (dataframe["close"] < dataframe["al_high_12"]) & (dataframe["al_close_pos"] < 0.35)
        heavy_down_close = (dataframe["al_range_pct"] > 1.7 * dataframe["al_atr_pct"]) & (dataframe["al_close_pos"] < 0.30)

        exit_signal = stop_break | target_reached | quality_failure | failed_breakout | heavy_down_close
        dataframe.loc[exit_signal, "exit_long"] = 1
        dataframe.loc[stop_break, "exit_tag"] = "stop_break"
        dataframe.loc[target_reached, "exit_tag"] = "fast_profit_take"
        dataframe.loc[quality_failure, "exit_tag"] = "quality_failure"
        dataframe.loc[failed_breakout, "exit_tag"] = "failed_breakout"
        dataframe.loc[heavy_down_close, "exit_tag"] = "heavy_down_close"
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
        stop_distance = max(float(last.get("al_stop_distance", 0.02)), 0.003)
        quality = float(last.get("al_quality", self.min_quality_to_enter))
        quality_multiplier = min(1.25, max(0.70, quality / 80.0))

        risk_sized = max_stake * self.wallet_risk_per_trade / stop_distance
        exposure_cap = max_stake * self.max_wallet_share_per_trade
        stake = min(proposed_stake * quality_multiplier, risk_sized, exposure_cap, max_stake)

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
            last.get("al_market_ok", 0) == 1
            and last.get("al_quality", 0.0) >= self.min_quality_to_enter
            and last.get("al_recent_sleeve_count", 0) >= 1
            and last.get("al_stop_distance", 1.0) <= self.max_atr_pct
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
        stop_distance = max(float(last.get("al_stop_distance", 0.02)), 0.003)

        if current_profit >= self.profit_take:
            return "profit_take"
        if current_profit <= self.emergency_loss:
            return "emergency_loss"
        if current_profit <= self.soft_loss and float(last.get("al_quality", 100.0)) < 55.0:
            return "soft_loss_quality_decay"
        if current_rate < float(last.get("al_stop_level", 0.0)):
            return "structure_stop"
        if held_candles >= self.max_trade_candles:
            return "time_exit"
        if current_profit > 0.004 and current_profit >= 0.75 * stop_distance and float(last.get("al_close_pos", 1.0)) < 0.40:
            return "protect_small_profit"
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
            {"method": "CooldownPeriod", "stop_duration_candles": 2},
            {
                "method": "StoplossGuard",
                "lookback_period_candles": 48,
                "trade_limit": 4,
                "stop_duration_candles": 12,
                "only_per_pair": False,
            },
            {
                "method": "MaxDrawdown",
                "lookback_period_candles": 96,
                "trade_limit": 10,
                "stop_duration_candles": 16,
                "max_allowed_drawdown": 0.10,
            },
        ]
