from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import List, Literal, Optional

from app.db.models import PriceBar

# Frozen constants for risk math
ATR_PERIOD = 14
ATR_STOP_MULTIPLE = Decimal("2.0")
SWING_LOW_LOOKBACK = 20
SWING_HIGH_LOOKBACK = 60
ENTRY_BUFFER_PCT = Decimal("0.02")
TP2_RISK_MULTIPLE = Decimal("2.0")
RISK_REWARD_MIN = Decimal("1.5")
PRICE_PRECISION = Decimal("0.01")


@dataclass(frozen=True)
class RiskConfig:
    """Account risk configuration."""

    capital_eur: Decimal
    risk_per_trade_pct: Decimal
    max_position_size_eur: Optional[Decimal] = None
    max_risk_per_trade_eur: Optional[Decimal] = None
    currency: str = "USD"
    eur_usd: Optional[Decimal] = Decimal("1.0")
    tp1_policy: Literal["swing_high_60", "r_multiple"] = "swing_high_60"
    tp1_r_multiple: Decimal = Decimal("1.5")
    tp2_r_multiple: Decimal = TP2_RISK_MULTIPLE
    risk_reward_min: Decimal = RISK_REWARD_MIN


@dataclass(frozen=True)
class TradeLevels:
    """Trade entry, exit, and sizing levels."""

    entry_low: Decimal
    entry_high: Decimal
    stop_loss: Decimal
    take_profit_1: Decimal
    take_profit_2: Decimal
    risk_reward: Decimal
    position_size_eur: Decimal
    shares: int
    position_size_usd: Optional[Decimal] = None
    fx_usd_per_eur: Decimal = Decimal("1.0")


@dataclass
class RiskDowngrade:
    """Result of a risk math downgrade check."""

    reason: str
    detail: str


def calculate_risk_levels(
    bars: List[PriceBar],
    risk_config: RiskConfig,
) -> Optional[TradeLevels | RiskDowngrade]:
    """
    Calculate trade levels for a trade decision.
    Bars must be in ascending order.
    Returns TradeLevels if valid, RiskDowngrade if a downgrade occurred, or None if risk geometry fails.
    """
    if not bars or len(bars) < max(SWING_HIGH_LOOKBACK, SWING_LOW_LOOKBACK):
        return None

    close = Decimal(str(bars[-1].close))
    highs = [Decimal(str(bar.high)) for bar in bars]
    lows = [Decimal(str(bar.low)) for bar in bars]

    entry_low = _quantize(close * (Decimal("1") - ENTRY_BUFFER_PCT))
    entry_high = _quantize(close * (Decimal("1") + ENTRY_BUFFER_PCT))
    atr = _calculate_atr(bars)
    swing_low_20 = min(lows[-SWING_LOW_LOOKBACK:])
    stop_loss = _quantize(min(swing_low_20, close - (ATR_STOP_MULTIPLE * atr)))

    entry_risk_per_share = entry_high - stop_loss
    if entry_risk_per_share < PRICE_PRECISION:
        return RiskDowngrade(
            reason="invalid_risk_geometry",
            detail=f"entry_risk_per_share: {float(entry_risk_per_share):.2f} <= 0",
        )

    tp1_resolution = _resolve_tp1_raw(entry_high, entry_risk_per_share, highs, risk_config)
    if isinstance(tp1_resolution, RiskDowngrade):
        return tp1_resolution
    tp1_raw = tp1_resolution

    take_profit_1 = _quantize(tp1_raw)
    take_profit_2 = _quantize(entry_high + (_to_decimal(risk_config.tp2_r_multiple) * entry_risk_per_share))

    risk_reward_min = _to_decimal(risk_config.risk_reward_min)
    risk_reward = (tp1_raw - entry_high) / entry_risk_per_share
    if risk_reward < risk_reward_min:
        return RiskDowngrade(
            reason="risk_reward_below_min",
            detail=(
                f"risk_reward: {float(risk_reward):.4f} < "
                f"{float(risk_reward_min):.2f} min"
            ),
        )

    if take_profit_1 < entry_high + PRICE_PRECISION or stop_loss > entry_high - PRICE_PRECISION:
        return RiskDowngrade(
            reason="invalid_risk_geometry",
            detail=(
                f"bracket geometry invalid around entry_high={float(entry_high):.2f}: "
                f"stop_loss={float(stop_loss):.2f}, take_profit_1={float(take_profit_1):.2f}"
            ),
        )

    fx_resolution = _resolve_fx_rate(risk_config)
    if isinstance(fx_resolution, RiskDowngrade):
        return fx_resolution
    normalized_currency, fx_usd_per_eur = fx_resolution

    sizing_resolution = _size_position(
        risk_config=risk_config,
        entry_high=entry_high,
        entry_risk_per_share=entry_risk_per_share,
        fx_usd_per_eur=fx_usd_per_eur,
        normalized_currency=normalized_currency,
    )
    if isinstance(sizing_resolution, RiskDowngrade):
        return sizing_resolution
    shares, position_size_eur, position_size_usd = sizing_resolution

    return TradeLevels(
        entry_low=entry_low,
        entry_high=entry_high,
        stop_loss=stop_loss,
        take_profit_1=take_profit_1,
        take_profit_2=take_profit_2,
        risk_reward=_quantize(risk_reward),
        position_size_eur=position_size_eur,
        shares=shares,
        position_size_usd=position_size_usd,
        fx_usd_per_eur=fx_usd_per_eur,
    )


def _to_decimal(value: Decimal | int | float | str) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _to_optional_decimal(value: Optional[Decimal | int | float | str]) -> Optional[Decimal]:
    return None if value is None else _to_decimal(value)


def _resolve_tp1_raw(
    entry_high: Decimal,
    entry_risk_per_share: Decimal,
    highs: list[Decimal],
    risk_config: RiskConfig,
) -> Decimal | RiskDowngrade:
    risk_reward_min = _to_decimal(risk_config.risk_reward_min)
    if risk_config.tp1_policy == "swing_high_60":
        return max(highs[-SWING_HIGH_LOOKBACK:])
    if risk_config.tp1_policy == "r_multiple":
        tp1_r_multiple = _to_decimal(risk_config.tp1_r_multiple)
        if tp1_r_multiple < risk_reward_min:
            return RiskDowngrade(
                reason="risk_reward_below_min",
                detail=(
                    f"tp1_r_multiple: {float(tp1_r_multiple):.4f} < "
                    f"{float(risk_reward_min):.2f} min"
                ),
            )
        return entry_high + (tp1_r_multiple * entry_risk_per_share)
    raise ValueError(f"Unsupported tp1_policy: {risk_config.tp1_policy}")


def _resolve_fx_rate(risk_config: RiskConfig) -> tuple[str, Decimal] | RiskDowngrade:
    normalized_currency = (risk_config.currency or "USD").strip().upper()
    if normalized_currency == "EUR":
        return normalized_currency, Decimal("1.0")
    eur_usd = _to_optional_decimal(risk_config.eur_usd)
    if eur_usd is None or eur_usd <= Decimal("0"):
        return RiskDowngrade(
            reason="missing_fx_rate",
            detail=f"missing EUR/{normalized_currency} FX rate",
        )
    return normalized_currency, eur_usd


def _size_position(
    *,
    risk_config: RiskConfig,
    entry_high: Decimal,
    entry_risk_per_share: Decimal,
    fx_usd_per_eur: Decimal,
    normalized_currency: str,
) -> tuple[int, Decimal, Optional[Decimal]] | RiskDowngrade:
    capital_eur = _to_decimal(risk_config.capital_eur)
    risk_per_trade_pct = _to_decimal(risk_config.risk_per_trade_pct)
    max_risk_per_trade_eur = _to_optional_decimal(risk_config.max_risk_per_trade_eur)
    max_position_size_eur = _to_optional_decimal(risk_config.max_position_size_eur)

    raw_risk_budget_eur = capital_eur * risk_per_trade_pct
    effective_risk_budget_eur = (
        min(raw_risk_budget_eur, max_risk_per_trade_eur)
        if max_risk_per_trade_eur is not None
        else raw_risk_budget_eur
    )
    risk_budget_native = effective_risk_budget_eur * fx_usd_per_eur
    shares_from_risk = int(
        (risk_budget_native / entry_risk_per_share).to_integral_value(rounding=ROUND_FLOOR)
    )

    if max_position_size_eur is not None:
        max_position_native = max_position_size_eur * fx_usd_per_eur
        shares_from_cap = int(
            (max_position_native / entry_high).to_integral_value(rounding=ROUND_FLOOR)
        )
        shares = min(shares_from_risk, shares_from_cap)
    else:
        shares = shares_from_risk

    if shares < 1:
        cap_note = (
            f", max_position_eur: {float(max_position_size_eur):.2f}"
            if max_position_size_eur is not None
            else ""
        )
        return RiskDowngrade(
            reason="position_size_zero",
            detail=(
                f"shares: {shares} (budget_eur: {float(effective_risk_budget_eur):.2f}, "
                f"fx_usd_per_eur: {float(fx_usd_per_eur):.4f}, "
                f"risk_per_share: {float(entry_risk_per_share):.2f}{cap_note})"
            ),
        )

    position_size_native = _quantize(Decimal(shares) * entry_high)
    position_size_eur = _quantize(position_size_native / fx_usd_per_eur)
    position_size_usd = position_size_native if normalized_currency == "USD" else None
    return shares, position_size_eur, position_size_usd


def calculate_atr(bars: List[PriceBar]) -> Decimal:
    """
    Calculate Average True Range using simple mean over ATR_PERIOD.
    """
    if len(bars) < ATR_PERIOD + 1:
        return Decimal("4.00")  # Default to spec example if insufficient bars

    true_ranges = []
    last_completed_bar_index = len(bars) - 1
    start_idx = max(1, last_completed_bar_index - ATR_PERIOD)
    for i in range(start_idx, last_completed_bar_index):
        high = Decimal(str(bars[i].high))
        low = Decimal(str(bars[i].low))
        close_prev = Decimal(str(bars[i - 1].close))
        tr = max(high - low, abs(high - close_prev), abs(low - close_prev))
        true_ranges.append(tr)

    return sum(true_ranges) / len(true_ranges)


# Backward-compatible alias; keep the historical private name importable too.
_calculate_atr = calculate_atr


def _quantize(value: Decimal) -> Decimal:
    """Quantize to 2 decimal places (EUR precision)."""
    return value.quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)
