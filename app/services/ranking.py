from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Mapping, Optional, Sequence

from app.db.models import PriceBar
from app.services.risk import calculate_atr

MOMENTUM_LOOKBACK_BARS = 126
ATR_FLOOR_PCT = Decimal("0.005")
CHECKLIST_MAX_SCORE = Decimal("11")
RANKING_SCORE_PRECISION = Decimal("0.000001")
ZERO = Decimal("0")
HALF = Decimal("0.5")
ONE = Decimal("1")

FACTOR_WEIGHTS: Mapping[str, Decimal] = {
    "rs_momentum": Decimal("0.35"),
    "trend_strength": Decimal("0.25"),
    "risk_reward": Decimal("0.20"),
    "quality_score": Decimal("0.20"),
}


@dataclass(frozen=True)
class RankingCandidate:
    """Inputs required to compute deterministic cross-sectional ranking factors."""

    ticker: str
    risk_reward: Optional[Decimal | float | int] = None
    confidence: Optional[Decimal | float | int] = None
    checklist_score: Optional[int] = None
    rs_momentum: Optional[Decimal | float | int] = None
    trend_strength: Optional[Decimal | float | int] = None
    bars: Optional[Sequence[PriceBar]] = None
    sma_200: Optional[Decimal | float | int] = None
    close_price: Optional[Decimal | float | int] = None


@dataclass(frozen=True)
class RankedScore:
    """Cross-sectional ranking output for a single active trade candidate."""

    ticker: str
    ranking_score: Decimal
    cross_sectional_rank: int
    risk_reward: Decimal
    confidence: Decimal
    rs_momentum: Optional[Decimal] = None
    trend_strength: Optional[Decimal] = None
    quality_score: Optional[Decimal] = None


def _to_finite_decimal(value: object) -> Optional[Decimal]:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return None
    if not dec.is_finite():
        return None
    return dec


def compute_rs_momentum(bars: Optional[Sequence[PriceBar]]) -> Optional[Decimal]:
    """Compute 6-month risk-adjusted return (ret_6m / max(atr_pct, ATR_FLOOR_PCT)).

    `bars` must be ordered ascending by bar_date (`[oldest, ..., latest]`).
    """
    if not bars or len(bars) < 2:
        return None

    base_idx = -min(MOMENTUM_LOOKBACK_BARS + 1, len(bars))
    close_t = _to_finite_decimal(bars[-1].close)
    close_base = _to_finite_decimal(bars[base_idx].close)
    if close_t is None or close_base is None or close_t <= ZERO or close_base <= ZERO:
        return None

    try:
        atr = calculate_atr(list(bars))
    except (ArithmeticError, ValueError, TypeError):
        return None

    if not atr.is_finite() or atr < ZERO:
        return None

    ret_6m = (close_t - close_base) / close_base
    atr_pct = max(atr / close_t, ATR_FLOOR_PCT)
    rs_momentum = ret_6m / atr_pct
    return rs_momentum if rs_momentum.is_finite() else None


def compute_trend_strength(close_price: object, sma_200: object) -> Optional[Decimal]:
    """Compute normalized distance above SMA-200: (close - sma_200) / sma_200."""
    close_dec = _to_finite_decimal(close_price)
    sma_dec = _to_finite_decimal(sma_200)
    if close_dec is None or sma_dec is None or close_dec <= ZERO or sma_dec <= ZERO:
        return None
    trend = (close_dec - sma_dec) / sma_dec
    return trend if trend.is_finite() else None


def compute_quality_score(checklist_score: Optional[int]) -> Optional[Decimal]:
    """Normalize checklist score onto [0, 1] using the 11-point scale."""
    score_dec = _to_finite_decimal(checklist_score)
    if score_dec is None or score_dec < ZERO:
        return None
    quality = score_dec / CHECKLIST_MAX_SCORE
    return quality if quality.is_finite() else None


def _extract_factors(candidate: RankingCandidate) -> dict[str, Optional[Decimal]]:
    rs_momentum = (
        _to_finite_decimal(candidate.rs_momentum)
        if candidate.rs_momentum is not None
        else compute_rs_momentum(candidate.bars)
    )

    if candidate.trend_strength is not None:
        trend_strength = _to_finite_decimal(candidate.trend_strength)
    else:
        resolved_close: object = candidate.close_price
        if resolved_close is None and candidate.bars:
            resolved_close = candidate.bars[-1].close
        trend_strength = compute_trend_strength(resolved_close, candidate.sma_200)

    rr_dec = _to_finite_decimal(candidate.risk_reward)
    risk_reward = rr_dec if (rr_dec is not None and rr_dec > ZERO) else None
    quality_score = compute_quality_score(candidate.checklist_score)

    return {
        "rs_momentum": rs_momentum,
        "trend_strength": trend_strength,
        "risk_reward": risk_reward,
        "quality_score": quality_score,
    }


def _factor_percentiles(values: Sequence[Optional[Decimal]]) -> list[Decimal]:
    non_missing = [val for val in values if val is not None]
    count = len(non_missing)
    if count == 0:
        return [ZERO for _ in values]

    denominator = Decimal(count)
    result: list[Decimal] = []
    for val in values:
        if val is None:
            result.append(ZERO)
            continue
        count_less = sum(1 for other in non_missing if other < val)
        count_equal = sum(1 for other in non_missing if other == val)
        pct = (Decimal(count_less) + (HALF * Decimal(count_equal))) / denominator
        result.append(pct)
    return result


def _quantize_ranking_score(raw_score: Decimal) -> Decimal:
    quantized = raw_score.quantize(RANKING_SCORE_PRECISION, rounding=ROUND_HALF_UP)
    return max(Decimal("0.000000"), min(Decimal("1.000000"), quantized))


def rank_candidates(candidates: Sequence[RankingCandidate]) -> list[RankedScore]:
    """Compute cross-sectional factor percentile scores and assign 1-indexed ranks."""
    if not candidates:
        return []

    factor_rows = [_extract_factors(candidate) for candidate in candidates]
    percentiles_by_factor = {
        factor: _factor_percentiles([row[factor] for row in factor_rows])
        for factor in FACTOR_WEIGHTS
    }

    scored: list[RankedScore] = []
    for idx, candidate in enumerate(candidates):
        factors = factor_rows[idx]
        raw_score = sum(
            (FACTOR_WEIGHTS[factor] * percentiles_by_factor[factor][idx] for factor in FACTOR_WEIGHTS),
            ZERO,
        )
        rr_tie = factors["risk_reward"] if factors["risk_reward"] is not None else ZERO
        conf_raw = _to_finite_decimal(candidate.confidence)
        conf_tie = conf_raw if (conf_raw is not None and conf_raw > ZERO) else ZERO
        scored.append(
            RankedScore(
                ticker=candidate.ticker,
                ranking_score=_quantize_ranking_score(raw_score),
                cross_sectional_rank=0,
                risk_reward=rr_tie,
                confidence=conf_tie,
                rs_momentum=factors["rs_momentum"],
                trend_strength=factors["trend_strength"],
                quality_score=factors["quality_score"],
            )
        )

    ordered = sorted(
        scored,
        key=lambda item: (
            -item.ranking_score,
            -item.risk_reward,
            -item.confidence,
            item.ticker,
        ),
    )
    return [
        RankedScore(
            ticker=item.ticker,
            ranking_score=item.ranking_score,
            cross_sectional_rank=rank_idx,
            risk_reward=item.risk_reward,
            confidence=item.confidence,
            rs_momentum=item.rs_momentum,
            trend_strength=item.trend_strength,
            quality_score=item.quality_score,
        )
        for rank_idx, item in enumerate(ordered, start=1)
    ]


def compute_cross_sectional_scores(candidates: Sequence[RankingCandidate]) -> dict[str, RankedScore]:
    """Compute cross-sectional scores keyed by ticker in deterministic ranked order."""
    return {item.ticker: item for item in rank_candidates(candidates)}
