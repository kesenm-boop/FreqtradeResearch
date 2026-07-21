# pragma pylint: disable=missing-docstring, invalid-name
"""
TrendMomentumSpotStrategy (Simplified v2)
==========================================
Binance SPOT, long-only, 15m timeframe, Freqtrade Interface V3.

SIMPLIFICATION PASS NOTES
--------------------------
Compared to the previous version, this strategy removes Supertrend, RSI, and
CMF because each measured information that substantially overlapped with an
indicator already present (see conversation write-up for the full redundancy
analysis). Hyperopt surface reduced from ~15 parameters to 2. Every remaining
indicator has a distinct, non-overlapping job. This is a deliberate trade of
"more" for "more robust and less overfittable" — consistent with the stated
priority order: drawdown > profit factor > stability > robustness > simplicity.

MODULES (single responsibility each)
-------------------------------------
1. Trend Detection   : EMA50/EMA200 (15m) + EMA200 (1h, informative)
2. Trend Strength     : ADX (chop/sideways rejection)
3. Momentum            : MACD histogram (rising, positive)
4. Volume               : OBV slope (accumulation confirmation)
5. Volatility/Pump Guard: ATR (dual use: stoploss sizing + pump-candle rejection)
6. Extension Guard      : distance of close above EMA50 (anti blow-off-top)
7. Risk Management      : ATR-based initial stop + fixed-stage trailing lock-in
8. Trade Protection     : CooldownPeriod, StoplossGuard, MaxDrawdown

NO AI / ML / FreqAI / Grid / DCA / Martingale / Futures / Shorts / Leverage.
ZERO LOOKAHEAD: every indicator and every custom callback reads only data
from CLOSED candles (see "Lookahead safety" comments at each site below).
"""

from datetime import datetime
from typing import Optional

import numpy as np
import talib.abstract as ta
from pandas import DataFrame

from freqtrade.persistence import Trade
from freqtrade.strategy import (
    IStrategy,
    IntParameter,
    DecimalParameter,
    merge_informative_pair,
)


class BinanceSpotLiquidityReclaim15m(IStrategy):
    """
    Long-only trend-following strategy for Binance Spot, 15m timeframe.
    Minimal-indicator, minimal-hyperopt design (see module docstring).
    """

    INTERFACE_VERSION = 3

    # ------------------------------------------------------------------
    # General strategy settings (Interface V3 requirements)
    # ------------------------------------------------------------------
    timeframe = "15m"
    can_short = False
    trading_mode = "spot"

    process_only_new_candles = True   # never process an in-progress candle twice
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Must cover the longest lookback used anywhere (EMA200 + informative merge warmup)
    startup_candle_count: int = 220

    # Static fallback ROI — a safety net only. Real exits are signal/trailing driven.
    # Kept intentionally simple (2 stages) rather than heavily tiered.
    minimal_roi = {
        "0": 0.12,
        "240": 0.04,
    }

    # Initial hard stoploss ceiling; custom_stoploss() below refines this dynamically
    # per-trade using ATR. This value is only ever hit if ATR data is unavailable.
    stoploss = -0.10

    # We manage trailing ourselves via custom_stoploss for full, transparent control.
    trailing_stop = False

    order_types = {
        "entry": "limit",
        "exit": "limit",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }

    # ------------------------------------------------------------------
    # FIXED CONSTANTS (deliberately NOT hyperopted)
    # ------------------------------------------------------------------
    # Rationale: these are either (a) canonical, widely-used values whose
    # robustness comes precisely from NOT being curve-fit (EMA periods, MACD
    # periods), or (b) safety-guard thresholds where a "reasonable, sane"
    # constant is preferable to letting hyperopt drag them to an overfit
    # extreme (pump/extension guards, trailing stages).
    EMA_FAST_PERIOD = 50
    EMA_SLOW_PERIOD = 200
    ADX_PERIOD = 14
    ATR_PERIOD = 14
    OBV_SLOPE_WINDOW = 5          # candles used to judge OBV direction
    PUMP_ATR_MULTIPLIER = 2.5     # candle range beyond 3x ATR = reject (pump/parabolic)
    MAX_EXTENSION_ABOVE_EMA = 0.04  # 4% above EMA50 = "too extended, don't chase"

    # Staged trailing profit lock-in thresholds (profit ratio -> lock fraction)
    TRAIL_TRIGGER_1 = 0.015
    TRAIL_TRIGGER_2 = 0.04
    TRAIL_TRIGGER_3 = 0.08

    # ------------------------------------------------------------------
    # HYPEROPT PARAMETERS — minimum necessary set (2 total)
    # ------------------------------------------------------------------
    # adx_threshold: the one knob that meaningfully differs by asset/regime
    # (how strong must a trend be before we trust it). Directly alpha-relevant.
    adx_threshold = IntParameter(18, 32, default=26, space="buy", optimize=True)

    # atr_stop_multiplier: directly controls the drawdown/profit-factor
    # trade-off, which is the #1 stated priority of this strategy. This is
    # the single highest-leverage risk parameter, so it earns its hyperopt slot.
    atr_stop_multiplier = DecimalParameter(1.5, 4.0, default=2.5, decimals=1, space="sell", optimize=True)

    informative_timeframe = "1h"

    # ------------------------------------------------------------------
    # MODULE 8: Trade Protection (account-level safety net)
    # ------------------------------------------------------------------
    @property
    def protections(self):
        return [
            {
                # Pause trading a pair briefly after any exit, to avoid
                # immediately re-entering into the same noisy conditions.
                "method": "CooldownPeriod",
                "stop_duration_candles": 4,
            },
            {
                # If a pair stops out repeatedly in a short window, stop
                # trading it for a longer cooldown — protects against a
                # persistently bad regime for one specific coin.
                "method": "StoplossGuard",
                "lookback_period_candles": 96,   # 24h on 15m candles
                "trade_limit": 2,
                "stop_duration_candles": 24,
                "only_per_pair": True,
            },
            {
                # Portfolio-level circuit breaker: if overall drawdown gets
                # too steep, pause all new entries until things stabilize.
                "method": "MaxDrawdown",
                "lookback_period_candles": 200,
                "trade_limit": 10,
                "stop_duration_candles": 48,
                "max_allowed_drawdown": 0.15,
            },
        ]

    # ------------------------------------------------------------------
    # MODULE 1b: Higher-timeframe trend confirmation (informative pair)
    # ------------------------------------------------------------------
    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        return [(pair, self.informative_timeframe) for pair in pairs]

    def _get_informative_indicators(self, metadata: dict) -> DataFrame:
        """
        Fetch the 1h dataframe and compute its trend flag.

        Lookahead safety: self.dp.get_pair_dataframe() returns only CLOSED
        1h candles during backtesting/hyperopt (freqtrade enforces this).
        In dry-run/live, the data provider likewise only exposes completed
        candles for the informative timeframe by the time this runs.
        """
        informative = self.dp.get_pair_dataframe(
            pair=metadata["pair"], timeframe=self.informative_timeframe
        )
        informative["ema200_1h"] = ta.EMA(informative, timeperiod=self.EMA_SLOW_PERIOD)
        informative["1h_bullish"] = (informative["close"] > informative["ema200_1h"]).astype(int)
        return informative

    # ------------------------------------------------------------------
    # Indicators (populate_indicators is called once per pair, per candle
    # batch, BEFORE entry/exit logic — this is where all TA is computed)
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # ---- MODULE 1: Trend Detection (15m + 1h) ----
        # merge_informative_pair aligns each 15m row with the last CLOSED 1h
        # candle at or before that timestamp (merge_asof "backward" direction
        # under the hood) — this is the standard, non-lookahead way to bring
        # higher-timeframe context into a lower-timeframe dataframe.
        informative = self._get_informative_indicators(metadata)
        dataframe = merge_informative_pair(
            dataframe, informative, self.timeframe, self.informative_timeframe, ffill=True
        )

        dataframe["ema_fast"] = ta.EMA(dataframe, timeperiod=self.EMA_FAST_PERIOD)
        dataframe["ema_slow"] = ta.EMA(dataframe, timeperiod=self.EMA_SLOW_PERIOD)

        # ---- MODULE 2: Trend Strength ----
        dataframe["adx"] = ta.ADX(dataframe, timeperiod=self.ADX_PERIOD)

        # ---- MODULE 3: Momentum ----
        macd = ta.MACD(dataframe)  # standard 12/26/9 — deliberately not hyperopted
        dataframe["macdhist"] = macd["macdhist"]
        # shift(1) = previous CLOSED candle's value. Never shift(-1) (future) anywhere.
        dataframe["macdhist_prev"] = dataframe["macdhist"].shift(1)

        # ---- MODULE 4: Volume ----
        dataframe["obv"] = ta.OBV(dataframe)
        dataframe["obv_slope"] = dataframe["obv"] - dataframe["obv"].shift(self.OBV_SLOPE_WINDOW)

        # ---- MODULE 5: Volatility / Pump Guard ----
        dataframe["atr"] = ta.ATR(dataframe, timeperiod=self.ATR_PERIOD)
        dataframe["candle_range"] = (dataframe["high"] - dataframe["low"]).abs()
        dataframe["is_pump_candle"] = (
            dataframe["candle_range"] > (dataframe["atr"] * self.PUMP_ATR_MULTIPLIER)
        )

        # ---- MODULE 6: Extension Guard ----
        dataframe["ext_above_ema_fast"] = (
            (dataframe["close"] - dataframe["ema_fast"]) / dataframe["ema_fast"]
        )

        return dataframe

    # ------------------------------------------------------------------
    # Entry logic — Interface V3 requires enter_long / enter_tag columns
    # ------------------------------------------------------------------
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # Trend Detection: 15m structure + 1h regime must both agree.
        trend_ok = (
            (dataframe["ema_fast"] > dataframe["ema_slow"])
            & (dataframe["close"] > dataframe["ema_fast"])
            & (dataframe["1h_bullish_1h"] == 1)
        )

        # Trend Strength: reject sideways/choppy conditions.
        strength_ok = dataframe["adx"] > self.adx_threshold.value

        # Momentum: trend must be accelerating, not just present.
        momentum_ok = (
            (dataframe["macdhist"] > 0.02)
            & (dataframe["macdhist"] > dataframe["macdhist_prev"])
        )

        # Volume: buying pressure must be real.
        volume_ok = dataframe["obv_slope"] > 0

        # Guards: don't chase parabolic candles or already-extended price.
        not_extended = dataframe["ext_above_ema_fast"] <= self.MAX_EXTENSION_ABOVE_EMA
        not_pump = ~dataframe["is_pump_candle"]

        entry_condition = (
            trend_ok
            & strength_ok
            & momentum_ok
            & volume_ok
            & not_extended
            & not_pump
            & (dataframe["volume"] > 0)
        )

        dataframe.loc[entry_condition, ["enter_long", "enter_tag"]] = (1, "trend_momentum_entry")

        return dataframe

    # ------------------------------------------------------------------
    # Exit logic — multi-condition, never a single indicator triggers exit
    # ------------------------------------------------------------------
    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        # Structure break: the core trend definition has flipped.
        structure_break = dataframe["ema_fast"] < dataframe["ema_slow"]

        # Independent confirmation #1: trend has lost strength.
        strength_collapse = dataframe["adx"] < (self.adx_threshold.value * 0.8)

        # Independent confirmation #2: momentum is fading while price is weak.
        momentum_failure = dataframe["macdhist"] < dataframe["macdhist_prev"]

        # Require the structure break AND at least one independent
        # confirmation — avoids exiting on one noisy signal alone.
        exit_condition = structure_break & (strength_collapse | momentum_failure)

        dataframe.loc[exit_condition, ["exit_long", "exit_tag"]] = (1, "trend_weakening_exit")

        return dataframe

    # ------------------------------------------------------------------
    # MODULE 7: Risk Management — ATR-based stop + staged trailing lock-in
    # ------------------------------------------------------------------
    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> float:
        """
        Lookahead safety: get_analyzed_dataframe() returns the dataframe as
        of the last CLOSED candle only — this is guaranteed by freqtrade's
        dataprovider in both backtesting and live/dry-run.
        """
        dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        if dataframe is None or dataframe.empty:
            return self.stoploss

        last_candle = dataframe.iloc[-1]
        atr = last_candle.get("atr", None)

        if atr is None or atr <= 0 or trade.open_rate <= 0:
            initial_stop = self.stoploss
        else:
            atr_stop_distance = (self.atr_stop_multiplier.value * atr) / trade.open_rate
            initial_stop = -abs(atr_stop_distance)

        # Staged profit lock-in: as profit grows, tighten the stop so gains
        # are protected without capping upside on a still-strong trend.
        if current_profit >= self.TRAIL_TRIGGER_3:
            return max(initial_stop, -(current_profit * 0.35))
        elif current_profit >= self.TRAIL_TRIGGER_2:
            return max(initial_stop, -(current_profit * 0.55))
        elif current_profit >= self.TRAIL_TRIGGER_1:
            return max(initial_stop, -(current_profit * 0.80))

        return initial_stop

    # ------------------------------------------------------------------
    # Safety-net exit for sharp reversals mid-candle
    # ------------------------------------------------------------------
    def custom_exit(
        self,
        pair: str,
        trade: Trade,
        current_time: datetime,
        current_rate: float,
        current_profit: float,
        **kwargs,
    ) -> Optional[str]:

        dataframe, _ = self.dp.get_analyzed_dataframe(pair=pair, timeframe=self.timeframe)
        if dataframe is None or dataframe.empty:
            return None

        last_candle = dataframe.iloc[-1]

        # If a large gain has built up and the core trend structure has
        # already flipped, exit defensively rather than wait for the
        # next populate_exit_trend evaluation.
        if current_profit > 0.10 and last_candle["ema_fast"] < last_candle["ema_slow"]:
            return "protect_large_gain"

        return None
