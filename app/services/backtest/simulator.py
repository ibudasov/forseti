from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Literal, Optional

import pandas as pd

from app.db.models import PriceBar
from app.ingestion.features import SMA_LONG
from app.ingestion.universe import SURVIVORSHIP_CAVEAT
from app.schemas.backtest import (
    BacktestCostModel,
    BacktestMetricsSummary,
    BacktestStrategyConfig,
    SimulatedTrade,
)
from app.services.analyzer import (
    SCORE_TRADE_MIN,
    STALE_PRICE_DATA_THRESHOLD_DAYS,
    _calculate_confidence,
)
from app.services.backtest.config import (
    BACKTEST_ENGINE_VERSION,
    compute_strategy_config_hash,
)
from app.services.backtest.data_loader import (
    LOOKBACK_BAR_LIMIT,
    BacktestDataset,
    TickerMarketData,
    bars_up_to,
    resolve_fundamental_as_of,
    resolve_next_earnings,
    resolve_technical_feature,
    resolve_vix_as_of,
)
from app.services.checklist import evaluate_checklist_with_diagnostics, has_short_term_uptrend
from app.services.ranking import (
    RankingCandidate,
    compute_rs_momentum,
    compute_trend_strength,
    rank_candidates,
)
from app.services.risk import (
    PRICE_PRECISION,
    RiskConfig,
    calculate_atr,
    calculate_risk_levels,
    RiskDowngrade,
)
from app.services.time_stop import (
    TIME_STOP_TRADING_SESSIONS,
    TimeStopCalculationError,
    _XNYS_CALENDAR,
    calculate_time_stop_at,
)
from app.services.vetoes import check_vetoes

RATE_PRECISION = Decimal("0.000001")
MONEY_PRECISION = Decimal("0.0001")
HUNDRED = Decimal("100")
BPS_DIVISOR = Decimal("10000")
CRITIC_HAIRCUT_SLOPE = Decimal("5.0")
CRITIC_HAIRCUT_MIN = Decimal("0.25")
HAIRCUT_PRECISION = Decimal("0.0001")
ANNUALIZATION_SESSIONS = Decimal("252")


@dataclass(frozen=True)
class SimulationResult:
    """In-memory simulation output prior to optional database persistence."""

    metrics: BacktestMetricsSummary
    trades: list[SimulatedTrade]


@dataclass(frozen=True)
class _PendingOrder:
    ticker: str
    sector_tag: str
    signal_date: date
    signal_session_idx: int
    limit_price: Decimal
    stop_loss: Decimal
    take_profit_1: Decimal
    take_profit_2: Decimal
    shares: int
    time_stop_at: date
    confidence: Decimal
    risk_reward: Decimal
    warnings: tuple[str, ...]
    checklist_score: int = 0
    rs_momentum: Optional[Decimal] = None
    trend_200: Optional[Decimal] = None
    critic_penalty: Optional[Decimal] = None
    critic_haircut_multiplier: Optional[Decimal] = None


@dataclass
class _OpenPosition:
    ticker: str
    sector_tag: str
    signal_date: date
    fill_date: date
    shares: int
    remaining_shares: int
    limit_price: Decimal
    entry_fill_price: Decimal
    initial_stop_loss: Decimal
    active_stop: Decimal
    take_profit_1: Decimal
    take_profit_2: Decimal
    time_stop_at: date
    confidence: Decimal
    risk_reward: Decimal
    warnings: tuple[str, ...]
    entry_cost_eur: Decimal
    total_costs_eur: Decimal
    exit_gross_eur: Decimal = Decimal("0")
    tp1_hit: bool = False
    tp1_exit_date: Optional[date] = None
    tp1_exit_price: Optional[Decimal] = None
    tp1_shares: int = 0
    pending_next_bar_stop: Optional[Decimal] = None
    critic_penalty: Optional[Decimal] = None
    critic_haircut_multiplier: Optional[Decimal] = None


@dataclass
class _PortfolioState:
    cash_eur: Decimal
    peak_equity_eur: Decimal
    last_equity_eur: Decimal
    last_drawdown_eur: Decimal = Decimal("0")
    max_drawdown_eur: Decimal = Decimal("0")
    max_drawdown_pct: Decimal = Decimal("0")
    cancelled_orders: int = 0
    pending_orders: dict[str, _PendingOrder] = field(default_factory=dict)
    open_positions: dict[str, _OpenPosition] = field(default_factory=dict)
    closed_trades: list[SimulatedTrade] = field(default_factory=list)
    last_close_by_ticker: dict[str, Decimal] = field(default_factory=dict)
    daily_returns: list[Decimal] = field(default_factory=list)


def run_walk_forward_simulation(
    dataset: BacktestDataset,
    config: BacktestStrategyConfig,
    *,
    engine_version: str = BACKTEST_ENGINE_VERSION,
) -> SimulationResult:
    """Execute a zero-LLM point-in-time walk-forward simulation over `dataset`."""
    state = _init_portfolio_state(dataset, config)
    last_session_idx = len(dataset.sessions) - 1

    for session_idx, session_date in enumerate(dataset.sessions):
        _expire_pending_orders(state, session_idx, session_date, config)
        _process_pending_fills(state, dataset, session_date, config)
        _process_open_position_exits(state, dataset, session_date, config)
        _update_daily_mtm(state, dataset, session_date, config)
        if session_idx < last_session_idx:
            _generate_close_signals(state, dataset, session_idx, session_date, config)

    return _build_simulation_result(
        state=state,
        dataset=dataset,
        config=config,
        engine_version=engine_version,
    )


def _init_portfolio_state(
    dataset: BacktestDataset,
    config: BacktestStrategyConfig,
) -> _PortfolioState:
    initial_closes: dict[str, Decimal] = {}
    for ticker, data in dataset.tickers.items():
        prior_bars = bars_up_to(data, dataset.start_date, limit=1)
        if prior_bars:
            initial_closes[ticker] = Decimal(str(prior_bars[-1].close))

    return _PortfolioState(
        cash_eur=config.account_size_eur,
        peak_equity_eur=config.account_size_eur,
        last_equity_eur=config.account_size_eur,
        last_close_by_ticker=initial_closes,
    )


def _expire_pending_orders(
    state: _PortfolioState,
    session_idx: int,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    for ticker in list(state.pending_orders):
        order = state.pending_orders[ticker]
        expired_by_time_stop = session_date >= order.time_stop_at
        expired_by_session_cap = (
            config.order_expiry_sessions is not None
            and (session_idx - order.signal_session_idx) > config.order_expiry_sessions
        )
        if expired_by_time_stop or expired_by_session_cap:
            del state.pending_orders[ticker]
            state.cancelled_orders += 1


def _process_pending_fills(
    state: _PortfolioState,
    dataset: BacktestDataset,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    eligible = _eligible_pending_orders(state, dataset, session_date)
    ordered = _order_eligible_pending_orders(eligible, config.slot_ranking)
    throttled = _is_drawdown_throttled(state, config)
    if throttled and config.drawdown_throttle_mode == "halt":
        return

    for order in ordered:
        if order.ticker in state.open_positions:
            del state.pending_orders[order.ticker]
            continue
        effective_order = _resolve_effective_order(order, throttled, config)
        if effective_order is None:
            continue
        if not _passes_slot_caps(state, effective_order, config):
            continue

        bar = dataset.tickers[effective_order.ticker].bar_by_date[session_date]
        _attempt_fill_order(state, effective_order, bar, session_date, config)


def _resolve_effective_order(
    order: _PendingOrder,
    throttled: bool,
    config: BacktestStrategyConfig,
) -> Optional[_PendingOrder]:
    if not throttled:
        return order
    scaled_shares = int(
        (Decimal(order.shares) * config.drawdown_risk_multiplier).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    if scaled_shares < 1:
        return None
    return replace(order, shares=scaled_shares)


def _eligible_pending_orders(
    state: _PortfolioState,
    dataset: BacktestDataset,
    session_date: date,
) -> list[_PendingOrder]:
    eligible: list[_PendingOrder] = []
    for ticker, order in state.pending_orders.items():
        bar = dataset.tickers[ticker].bar_by_date.get(session_date)
        if bar is None:
            continue
        if Decimal(str(bar.low)) <= order.limit_price:
            eligible.append(order)
    return eligible


def _order_eligible_pending_orders(
    eligible: list[_PendingOrder],
    ranking: str,
) -> list[_PendingOrder]:
    if ranking == "cross_sectional_rs":
        by_ticker = {order.ticker: order for order in eligible}
        ranked = rank_candidates(
            [
                RankingCandidate(
                    ticker=order.ticker,
                    risk_reward=order.risk_reward,
                    confidence=order.confidence,
                    checklist_score=order.checklist_score,
                    rs_momentum=order.rs_momentum,
                    trend_strength=order.trend_200,
                )
                for order in eligible
            ]
        )
        return [by_ticker[item.ticker] for item in ranked]
    return sorted(eligible, key=lambda item: _slot_sort_key(item, ranking))


def _slot_sort_key(
    order: _PendingOrder,
    ranking: str,
) -> (
    tuple[Decimal, Decimal, Decimal, str]
    | tuple[Decimal, Decimal, str]
    | tuple[str]
):
    if ranking == "risk_reward_x_confidence":
        return (
            -(order.risk_reward * order.confidence),
            -order.risk_reward,
            -order.confidence,
            order.ticker,
        )
    if ranking == "risk_reward_desc":
        return (-order.risk_reward, -order.confidence, order.ticker)
    if ranking == "ticker_asc":
        return (order.ticker,)
    return (-order.confidence, -order.risk_reward, order.ticker)


def _is_drawdown_throttled(state: _PortfolioState, config: BacktestStrategyConfig) -> bool:
    eur_throttled = (
        config.drawdown_throttle_eur is not None
        and state.last_drawdown_eur >= config.drawdown_throttle_eur
    )
    pct_throttled = (
        config.drawdown_throttle_pct is not None
        and state.peak_equity_eur > Decimal("0")
        and (state.last_drawdown_eur / state.peak_equity_eur) >= config.drawdown_throttle_pct
    )
    return eur_throttled or pct_throttled


def _passes_slot_caps(
    state: _PortfolioState,
    order: _PendingOrder,
    config: BacktestStrategyConfig,
) -> bool:
    if (
        config.max_open_positions is not None
        and len(state.open_positions) >= config.max_open_positions
    ):
        return False
    if config.max_positions_per_sector is not None:
        sector_count = sum(
            1
            for pos in state.open_positions.values()
            if pos.sector_tag == order.sector_tag
        )
        if sector_count >= config.max_positions_per_sector:
            return False
    return True


def _attempt_fill_order(
    state: _PortfolioState,
    order: _PendingOrder,
    bar: PriceBar,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    bar_open = Decimal(str(bar.open))
    fill_price = bar_open if bar_open <= order.limit_price else order.limit_price
    gross_notional_eur = Decimal(order.shares) * fill_price * config.fx_eur_per_usd
    entry_cost_eur = _side_cost_eur(gross_notional_eur, config.cost_model)

    if state.cash_eur < gross_notional_eur + entry_cost_eur:
        return
    if not _passes_portfolio_heat_cap(
        state,
        order,
        fill_price,
        config,
        session_date=session_date,
    ):
        return

    del state.pending_orders[order.ticker]
    state.cash_eur -= gross_notional_eur + entry_cost_eur
    position = _OpenPosition(
        ticker=order.ticker,
        sector_tag=order.sector_tag,
        signal_date=order.signal_date,
        fill_date=session_date,
        shares=order.shares,
        remaining_shares=order.shares,
        limit_price=order.limit_price,
        entry_fill_price=fill_price,
        initial_stop_loss=order.stop_loss,
        active_stop=order.stop_loss,
        take_profit_1=order.take_profit_1,
        take_profit_2=order.take_profit_2,
        time_stop_at=order.time_stop_at,
        confidence=order.confidence,
        risk_reward=order.risk_reward,
        warnings=order.warnings,
        entry_cost_eur=entry_cost_eur,
        total_costs_eur=entry_cost_eur,
        critic_penalty=order.critic_penalty,
        critic_haircut_multiplier=order.critic_haircut_multiplier,
    )
    state.open_positions[order.ticker] = position
    _check_fill_date_protective_stop(state, position, bar, session_date, config)


def _open_heat_eur(
    state: _PortfolioState,
    fx_eur_per_usd: Decimal,
    *,
    sector_tag: Optional[str] = None,
) -> Decimal:
    total = Decimal("0")
    for pos in state.open_positions.values():
        if sector_tag is None or pos.sector_tag == sector_tag:
            total += _position_open_risk_eur(pos, fx_eur_per_usd)
    return total


def _passes_portfolio_heat_cap(
    state: _PortfolioState,
    order: _PendingOrder,
    fill_price: Decimal,
    config: BacktestStrategyConfig,
    *,
    session_date: Optional[date] = None,
) -> bool:
    if config.max_portfolio_heat_pct is None and config.max_sector_heat_pct is None:
        return True
    equity_eur = _portfolio_equity_eur(
        state,
        config.fx_eur_per_usd,
        session_date=session_date,
    )
    if equity_eur <= Decimal("0"):
        return False

    candidate_risk = (
        max(Decimal("0"), fill_price - order.stop_loss)
        * Decimal(order.shares)
        * config.fx_eur_per_usd
    )
    if config.max_portfolio_heat_pct is not None:
        existing_heat = _open_heat_eur(state, config.fx_eur_per_usd)
        if (existing_heat + candidate_risk) / equity_eur > config.max_portfolio_heat_pct:
            return False
    if config.max_sector_heat_pct is not None:
        sector_heat = _open_heat_eur(
            state,
            config.fx_eur_per_usd,
            sector_tag=order.sector_tag,
        )
        if (sector_heat + candidate_risk) / equity_eur > config.max_sector_heat_pct:
            return False
    return True


def _position_open_risk_eur(pos: _OpenPosition, fx_eur_per_usd: Decimal) -> Decimal:
    return (
        max(Decimal("0"), pos.entry_fill_price - pos.active_stop)
        * Decimal(pos.remaining_shares)
        * fx_eur_per_usd
    )


def _check_fill_date_protective_stop(
    state: _PortfolioState,
    pos: _OpenPosition,
    bar: PriceBar,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    bar_open = Decimal(str(bar.open))
    bar_low = Decimal(str(bar.low))
    if bar_open <= pos.active_stop:
        _close_position(state, pos, bar_open, session_date, "gap_through_stop", config)
        return
    if bar_low <= pos.active_stop:
        _close_position(state, pos, pos.active_stop, session_date, "stop_loss", config)


def _process_open_position_exits(
    state: _PortfolioState,
    dataset: BacktestDataset,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    for ticker in list(state.open_positions):
        pos = state.open_positions[ticker]
        if pos.fill_date == session_date:
            continue
        data = dataset.tickers[ticker]
        bar = data.bar_by_date.get(session_date)
        if bar is None:
            continue
        _evaluate_bar_exit_precedence(state, pos, data, bar, session_date, config)


def _evaluate_bar_exit_precedence(
    state: _PortfolioState,
    pos: _OpenPosition,
    data: TickerMarketData,
    bar: PriceBar,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    bar_open = Decimal(str(bar.open))
    bar_low = Decimal(str(bar.low))
    bar_high = Decimal(str(bar.high))
    bar_close = Decimal(str(bar.close))

    if bar_open <= pos.active_stop:
        _close_position(state, pos, bar_open, session_date, "gap_through_stop", config)
        return

    if bar_low <= pos.active_stop:
        reason = "trailing_stop" if pos.active_stop > pos.initial_stop_loss else "stop_loss"
        _close_position(state, pos, pos.active_stop, session_date, reason, config)
        return

    if _handle_take_profits(state, pos, bar_open, bar_high, session_date, config):
        return

    if session_date >= pos.time_stop_at:
        _close_position(state, pos, bar_close, session_date, "time_stop", config)
        return

    _apply_end_of_bar_stop_updates(pos, data, bar_close, session_date, config)


def _handle_take_profits(
    state: _PortfolioState,
    pos: _OpenPosition,
    bar_open: Decimal,
    bar_high: Decimal,
    session_date: date,
    config: BacktestStrategyConfig,
) -> bool:
    if not pos.tp1_hit and bar_high >= pos.take_profit_1:
        tp1_price = max(bar_open, pos.take_profit_1)
        tp1_qty = _tp1_exit_shares(pos, config)
        _record_exit_fill(state, pos, tp1_qty, tp1_price, config)
        pos.tp1_hit = True
        pos.tp1_exit_date = session_date
        pos.tp1_exit_price = tp1_price
        pos.tp1_shares = tp1_qty
        if pos.remaining_shares == 0:
            _finalize_closed_trade(state, pos, tp1_price, session_date, "take_profit_1", config)
            return True
        if config.trailing_stop_policy == "breakeven_after_tp1":
            pos.pending_next_bar_stop = max(pos.active_stop, pos.entry_fill_price)

    if pos.remaining_shares > 0 and bar_high >= pos.take_profit_2:
        tp2_price = max(bar_open, pos.take_profit_2)
        _close_position(state, pos, tp2_price, session_date, "take_profit_2", config)
        return True

    return False


def _tp1_exit_shares(pos: _OpenPosition, config: BacktestStrategyConfig) -> int:
    split_eligible = (
        pos.remaining_shares >= 2
        and pos.take_profit_2 > pos.take_profit_1
        and config.tp1_partial_exit_pct < Decimal("1")
    )
    if not split_eligible:
        return pos.remaining_shares
    raw = int(
        (Decimal(pos.remaining_shares) * config.tp1_partial_exit_pct).to_integral_value(
            rounding=ROUND_FLOOR
        )
    )
    return max(1, min(raw, pos.remaining_shares - 1))


def _apply_end_of_bar_stop_updates(
    pos: _OpenPosition,
    data: TickerMarketData,
    bar_close: Decimal,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    if pos.pending_next_bar_stop is not None:
        pos.active_stop = max(pos.active_stop, pos.pending_next_bar_stop)
        pos.pending_next_bar_stop = None

    if config.trailing_stop_policy == "atr_trail":
        bars_s = bars_up_to(data, session_date, limit=LOOKBACK_BAR_LIMIT)
        atr_s = calculate_atr(bars_s)
        trail_stop = _quantize_price(bar_close - (config.trailing_atr_multiple * atr_s))
        pos.active_stop = max(pos.active_stop, trail_stop)


def _record_exit_fill(
    state: _PortfolioState,
    pos: _OpenPosition,
    exit_shares: int,
    exit_price: Decimal,
    config: BacktestStrategyConfig,
) -> None:
    gross_proceeds_eur = Decimal(exit_shares) * exit_price * config.fx_eur_per_usd
    exit_cost_eur = _side_cost_eur(gross_proceeds_eur, config.cost_model)
    state.cash_eur += gross_proceeds_eur - exit_cost_eur
    pos.exit_gross_eur += gross_proceeds_eur
    pos.total_costs_eur += exit_cost_eur
    pos.remaining_shares -= exit_shares


def _close_position(
    state: _PortfolioState,
    pos: _OpenPosition,
    exit_price: Decimal,
    exit_date: date,
    exit_reason: str,
    config: BacktestStrategyConfig,
) -> None:
    _record_exit_fill(state, pos, pos.remaining_shares, exit_price, config)
    _finalize_closed_trade(state, pos, exit_price, exit_date, exit_reason, config)


def _finalize_closed_trade(
    state: _PortfolioState,
    pos: _OpenPosition,
    exit_price: Decimal,
    exit_date: date,
    exit_reason: str,
    config: BacktestStrategyConfig,
) -> None:
    del state.open_positions[pos.ticker]
    entry_gross_eur = Decimal(pos.shares) * pos.entry_fill_price * config.fx_eur_per_usd
    gross_pnl_eur = pos.exit_gross_eur - entry_gross_eur
    net_pnl_eur = gross_pnl_eur - pos.total_costs_eur
    state.closed_trades.append(
        _to_simulated_trade(
            pos=pos,
            status="closed",
            exit_date=exit_date,
            exit_price=exit_price,
            exit_reason=exit_reason,
            gross_pnl_eur=gross_pnl_eur,
            net_pnl_eur=net_pnl_eur,
            entry_gross_eur=entry_gross_eur,
        )
    )


def _update_daily_mtm(
    state: _PortfolioState,
    dataset: BacktestDataset,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    for ticker, data in dataset.tickers.items():
        bar = data.bar_by_date.get(session_date)
        if bar is not None:
            state.last_close_by_ticker[ticker] = Decimal(str(bar.close))

    equity_eur = _portfolio_equity_eur(state, config.fx_eur_per_usd)
    state.peak_equity_eur = max(state.peak_equity_eur, equity_eur)
    drawdown_eur = max(Decimal("0"), state.peak_equity_eur - equity_eur)
    drawdown_pct = (
        (drawdown_eur / state.peak_equity_eur) * HUNDRED
        if state.peak_equity_eur > Decimal("0")
        else Decimal("0")
    )
    state.max_drawdown_eur = max(state.max_drawdown_eur, drawdown_eur)
    state.max_drawdown_pct = max(state.max_drawdown_pct, drawdown_pct)
    state.last_drawdown_eur = drawdown_eur
    if state.last_equity_eur > Decimal("0"):
        state.daily_returns.append((equity_eur / state.last_equity_eur) - Decimal("1"))
    state.last_equity_eur = equity_eur


def _position_mark_price(
    state: _PortfolioState,
    pos: _OpenPosition,
    session_date: Optional[date],
) -> Decimal:
    if session_date is not None and pos.fill_date == session_date:
        return pos.entry_fill_price
    return state.last_close_by_ticker.get(pos.ticker, pos.entry_fill_price)


def _portfolio_equity_eur(
    state: _PortfolioState,
    fx_eur_per_usd: Decimal,
    *,
    session_date: Optional[date] = None,
) -> Decimal:
    open_value_eur = sum(
        (
            Decimal(pos.remaining_shares)
            * _position_mark_price(state, pos, session_date)
            * fx_eur_per_usd
            for pos in state.open_positions.values()
        ),
        Decimal("0"),
    )
    return state.cash_eur + open_value_eur


def _generate_close_signals(
    state: _PortfolioState,
    dataset: BacktestDataset,
    session_idx: int,
    session_date: date,
    config: BacktestStrategyConfig,
) -> None:
    equity_for_sizing = max(Decimal("0"), state.last_equity_eur)
    vix_close = resolve_vix_as_of(dataset, session_date)

    for ticker in sorted(dataset.tickers):
        if ticker in state.open_positions:
            continue
        data = dataset.tickers[ticker]
        if not data.is_active or session_date not in data.bar_by_date:
            continue
        order = _evaluate_ticker_signal(
            data=data,
            session_idx=session_idx,
            session_date=session_date,
            vix_close=vix_close,
            equity_for_sizing=equity_for_sizing,
            config=config,
        )
        if order is not None:
            state.pending_orders[ticker] = order


def _evaluate_ticker_signal(
    *,
    data: TickerMarketData,
    session_idx: int,
    session_date: date,
    vix_close: Optional[Decimal],
    equity_for_sizing: Decimal,
    config: BacktestStrategyConfig,
) -> Optional[_PendingOrder]:
    bars = bars_up_to(data, session_date, limit=LOOKBACK_BAR_LIMIT)
    if len(bars) < SMA_LONG:
        return None

    latest_bar = bars[-1]
    warnings, technical_feature, fundamental, next_earnings = _collect_pit_inputs(
        data, bars, latest_bar, session_date
    )

    veto = check_vetoes(
        rsi=technical_feature.rsi_14 if technical_feature else None,
        latest_bar=latest_bar,
        vix_close=vix_close,
        next_earnings=next_earnings,
        sma_200=technical_feature.sma_200 if technical_feature else None,
        today=session_date,
    )
    if veto is not None:
        return None

    score, checklist_results, _ = evaluate_checklist_with_diagnostics(
        latest_bar=latest_bar,
        fundamental=fundamental,
        technical_feature=technical_feature,
        vix_close=vix_close,
    )
    if score < SCORE_TRADE_MIN:
        return None
    if "stale_price_data" in warnings or "no_fundamentals" in warnings:
        return None
    if not has_short_term_uptrend(checklist_results):
        return None

    confidence = _calculate_confidence(score, warnings)
    return _build_pending_order(
        data=data,
        bars=bars,
        session_idx=session_idx,
        session_date=session_date,
        equity_for_sizing=equity_for_sizing,
        confidence=confidence,
        checklist_score=score,
        sma_200=technical_feature.sma_200 if technical_feature else None,
        warnings=warnings,
        config=config,
    )


def _collect_pit_inputs(
    data: TickerMarketData,
    bars: list[PriceBar],
    latest_bar: PriceBar,
    session_date: date,
):
    warnings: list[str] = []
    if (session_date - latest_bar.bar_date).days > STALE_PRICE_DATA_THRESHOLD_DAYS:
        warnings.append("stale_price_data")

    technical_feature = resolve_technical_feature(data, bars, session_date)
    if technical_feature is None:
        warnings.append("no_technical_features")

    fundamental = resolve_fundamental_as_of(data, session_date)
    if fundamental is None:
        warnings.append("no_fundamentals")

    next_earnings = resolve_next_earnings(data, session_date)
    if next_earnings is None:
        warnings.append("no_earnings_data")

    return warnings, technical_feature, fundamental, next_earnings


def _build_pending_order(
    *,
    data: TickerMarketData,
    bars: list[PriceBar],
    session_idx: int,
    session_date: date,
    equity_for_sizing: Decimal,
    confidence: Decimal,
    checklist_score: int,
    sma_200: Optional[Decimal],
    warnings: list[str],
    config: BacktestStrategyConfig,
) -> Optional[_PendingOrder]:
    if equity_for_sizing <= Decimal("0"):
        return None

    levels = _compute_trade_levels(bars, equity_for_sizing, config)
    if levels is None:
        return None
    limit_price, stop_loss, tp1, tp2, risk_reward, shares = levels
    haircut = _apply_ablation_haircut(
        shares=shares,
        checklist_score=checklist_score,
        config=config,
    )
    if haircut is None:
        return None
    adjusted_shares, critic_penalty, critic_haircut_multiplier = haircut
    time_stop_at = _resolve_time_stop_date(session_date, config.time_stop_sessions)

    return _PendingOrder(
        ticker=data.ticker,
        sector_tag=data.sector_tag,
        signal_date=session_date,
        signal_session_idx=session_idx,
        limit_price=limit_price,
        stop_loss=stop_loss,
        take_profit_1=tp1,
        take_profit_2=tp2,
        shares=adjusted_shares,
        time_stop_at=time_stop_at,
        confidence=confidence,
        risk_reward=risk_reward,
        warnings=tuple(warnings),
        checklist_score=checklist_score,
        rs_momentum=compute_rs_momentum(bars),
        trend_200=compute_trend_strength(bars[-1].close if bars else None, sma_200),
        critic_penalty=critic_penalty,
        critic_haircut_multiplier=critic_haircut_multiplier,
    )


def _apply_ablation_haircut(
    *,
    shares: int,
    checklist_score: int,
    config: BacktestStrategyConfig,
) -> Optional[tuple[int, Optional[Decimal], Optional[Decimal]]]:
    if config.critic_haircut_ablation_mode == "off":
        return shares, None, None
    if checklist_score > config.critic_soft_penalty_score_max:
        return shares, Decimal("0.0000"), Decimal("1.0000")
    penalty = config.critic_soft_penalty_amount
    raw_multiplier = Decimal("1.0") - (CRITIC_HAIRCUT_SLOPE * penalty)
    multiplier = max(
        CRITIC_HAIRCUT_MIN,
        min(Decimal("1.0"), raw_multiplier),
    ).quantize(HAIRCUT_PRECISION, rounding=ROUND_HALF_UP)
    adjusted_shares = int(
        (Decimal(shares) * multiplier).to_integral_value(rounding=ROUND_FLOOR)
    )
    if adjusted_shares < 1:
        return None
    return adjusted_shares, penalty, multiplier


def _compute_trade_levels(
    bars: list[PriceBar],
    equity_for_sizing: Decimal,
    config: BacktestStrategyConfig,
) -> Optional[tuple[Decimal, Decimal, Decimal, Decimal, Decimal, int]]:
    fx_usd_per_eur = (
        Decimal("1.0")
        if config.fx_eur_per_usd == Decimal("1.0")
        else (Decimal("1") / config.fx_eur_per_usd)
    )
    levels = calculate_risk_levels(
        bars,
        RiskConfig(
            capital_eur=equity_for_sizing,
            risk_per_trade_pct=config.risk_percentage,
            max_position_size_eur=config.max_position_size_eur,
            currency="USD",
            eur_usd=fx_usd_per_eur,
            tp1_policy=config.tp1_policy,
            tp1_r_multiple=config.tp1_r_multiple if config.tp1_r_multiple is not None else Decimal("1.5"),
            tp2_r_multiple=config.tp2_r_multiple,
        ),
    )
    if levels is None or isinstance(levels, RiskDowngrade):
        return None
    return (
        levels.entry_high,
        levels.stop_loss,
        levels.take_profit_1,
        levels.take_profit_2,
        levels.risk_reward,
        levels.shares,
    )


def _resolve_time_stop_date(signal_date: date, time_stop_sessions: int) -> date:
    if time_stop_sessions == TIME_STOP_TRADING_SESSIONS:
        return calculate_time_stop_at(signal_date)
    sessions_after = _XNYS_CALENDAR.sessions[
        _XNYS_CALENDAR.sessions > pd.Timestamp(signal_date)
    ]
    if len(sessions_after) < time_stop_sessions:
        raise TimeStopCalculationError(
            f"XNYS calendar has fewer than {time_stop_sessions} sessions "
            f"after {signal_date.isoformat()}."
        )
    return sessions_after[time_stop_sessions - 1].date()


def _side_cost_eur(gross_notional_eur: Decimal, cost_model: BacktestCostModel) -> Decimal:
    fx_bps = cost_model.fx_fee_bps if cost_model.fx_fee_bps > Decimal("0") else Decimal("0")
    total_bps = cost_model.slippage_bps + (cost_model.spread_bps / Decimal("2")) + fx_bps
    return (gross_notional_eur * (total_bps / BPS_DIVISOR)) + cost_model.commission_per_order_eur


def _build_simulation_result(
    *,
    state: _PortfolioState,
    dataset: BacktestDataset,
    config: BacktestStrategyConfig,
    engine_version: str,
) -> SimulationResult:
    open_trades = [
        _to_open_simulated_trade(state, pos, config)
        for pos in state.open_positions.values()
    ]
    all_trades = sorted(
        [*state.closed_trades, *open_trades],
        key=lambda item: (item.fill_date, item.signal_date, item.ticker),
    )

    closed_count = len(state.closed_trades)
    winning_trades = sum(1 for item in state.closed_trades if item.net_pnl_eur > Decimal("0"))
    losing_trades = closed_count - winning_trades
    win_rate = (
        _quantize_rate(Decimal(winning_trades) / Decimal(closed_count))
        if closed_count > 0
        else None
    )

    starting_equity = config.account_size_eur
    ending_equity = _portfolio_equity_eur(state, config.fx_eur_per_usd)
    total_costs = sum((item.costs_eur for item in all_trades), Decimal("0"))
    net_return_pct = ((ending_equity - starting_equity) / starting_equity) * HUNDRED
    gross_return_pct = (
        ((ending_equity + total_costs) - starting_equity) / starting_equity
    ) * HUNDRED

    metrics = BacktestMetricsSummary(
        total_trades=len(all_trades),
        closed_trades=closed_count,
        open_trades=len(open_trades),
        winning_trades=winning_trades,
        losing_trades=losing_trades,
        win_rate=win_rate,
        expectancy_r=_compute_expectancy_r(state.closed_trades, config.fx_eur_per_usd),
        sharpe_ratio=_compute_sharpe_ratio(state.daily_returns),
        gross_return_pct=_quantize_rate(gross_return_pct),
        net_return_after_costs_pct=_quantize_rate(net_return_pct),
        total_costs_eur=_quantize_money(total_costs),
        max_drawdown_eur=_quantize_money(state.max_drawdown_eur),
        max_drawdown_pct=_quantize_rate(state.max_drawdown_pct),
        phase1_drawdown_cap_eur=_quantize_money(config.phase1_max_drawdown_cap_eur),
        exceeded_drawdown_cap=state.max_drawdown_eur > config.phase1_max_drawdown_cap_eur,
        starting_equity_eur=_quantize_money(starting_equity),
        ending_equity_eur=_quantize_money(ending_equity),
        peak_equity_eur=_quantize_money(state.peak_equity_eur),
        cancelled_orders=state.cancelled_orders,
        sessions_evaluated=len(dataset.sessions),
        survivorship_caveat=SURVIVORSHIP_CAVEAT,
        engine_version=engine_version,
        strategy_config_hash=compute_strategy_config_hash(config),
    )
    return SimulationResult(metrics=metrics, trades=all_trades)


def _to_open_simulated_trade(
    state: _PortfolioState,
    pos: _OpenPosition,
    config: BacktestStrategyConfig,
) -> SimulatedTrade:
    mark_price = state.last_close_by_ticker.get(pos.ticker, pos.entry_fill_price)
    entry_gross_eur = Decimal(pos.shares) * pos.entry_fill_price * config.fx_eur_per_usd
    mtm_value_eur = Decimal(pos.remaining_shares) * mark_price * config.fx_eur_per_usd
    gross_pnl_eur = (pos.exit_gross_eur + mtm_value_eur) - entry_gross_eur
    net_pnl_eur = gross_pnl_eur - pos.total_costs_eur
    return _to_simulated_trade(
        pos=pos,
        status="open",
        exit_date=None,
        exit_price=None,
        exit_reason=None,
        gross_pnl_eur=gross_pnl_eur,
        net_pnl_eur=net_pnl_eur,
        entry_gross_eur=entry_gross_eur,
    )


def _to_simulated_trade(
    *,
    pos: _OpenPosition,
    status: Literal["open", "closed"],
    exit_date: Optional[date],
    exit_price: Optional[Decimal],
    exit_reason: Optional[str],
    gross_pnl_eur: Decimal,
    net_pnl_eur: Decimal,
    entry_gross_eur: Decimal,
) -> SimulatedTrade:
    gross_return_pct = (
        (gross_pnl_eur / entry_gross_eur) * HUNDRED
        if entry_gross_eur > Decimal("0")
        else Decimal("0")
    )
    net_return_pct = (
        (net_pnl_eur / entry_gross_eur) * HUNDRED
        if entry_gross_eur > Decimal("0")
        else Decimal("0")
    )
    return SimulatedTrade(
        ticker=pos.ticker,
        sector_tag=pos.sector_tag,
        signal_date=pos.signal_date,
        fill_date=pos.fill_date,
        exit_date=exit_date,
        status=status,
        shares=pos.shares,
        remaining_shares=pos.remaining_shares,
        limit_price=pos.limit_price,
        entry_fill_price=pos.entry_fill_price,
        initial_stop_loss=pos.initial_stop_loss,
        active_stop=pos.active_stop,
        take_profit_1=pos.take_profit_1,
        take_profit_2=pos.take_profit_2,
        time_stop_at=pos.time_stop_at,
        tp1_hit=pos.tp1_hit,
        tp1_exit_date=pos.tp1_exit_date,
        tp1_exit_price=pos.tp1_exit_price,
        tp1_shares=pos.tp1_shares,
        exit_price=exit_price,
        exit_reason=exit_reason,
        gross_pnl_eur=_quantize_money(gross_pnl_eur),
        net_pnl_eur=_quantize_money(net_pnl_eur),
        costs_eur=_quantize_money(pos.total_costs_eur),
        gross_return_pct=_quantize_rate(gross_return_pct),
        net_return_pct=_quantize_rate(net_return_pct),
        confidence=pos.confidence,
        risk_reward=pos.risk_reward,
        critic_penalty=pos.critic_penalty,
        critic_haircut_multiplier=pos.critic_haircut_multiplier,
        warnings=list(pos.warnings),
    )


def _compute_expectancy_r(
    closed_trades: list[SimulatedTrade],
    fx_eur_per_usd: Decimal,
) -> Optional[Decimal]:
    r_multiples: list[Decimal] = []
    for trade in closed_trades:
        per_share_risk = trade.entry_fill_price - trade.initial_stop_loss
        if per_share_risk <= Decimal("0"):
            per_share_risk = trade.limit_price - trade.initial_stop_loss
        initial_risk_eur = per_share_risk * Decimal(trade.shares) * fx_eur_per_usd
        if initial_risk_eur > Decimal("0"):
            r_multiples.append(trade.net_pnl_eur / initial_risk_eur)
    if not r_multiples:
        return None
    mean_r = sum(r_multiples, Decimal("0")) / Decimal(len(r_multiples))
    return _quantize_money(mean_r)


def _compute_sharpe_ratio(daily_returns: list[Decimal]) -> Optional[Decimal]:
    count = len(daily_returns)
    if count < 2:
        return None
    mean_r = sum(daily_returns, Decimal("0")) / Decimal(count)
    var_r = sum(
        ((ret - mean_r) ** 2 for ret in daily_returns),
        Decimal("0"),
    ) / Decimal(count - 1)
    if var_r <= Decimal("0"):
        return None
    sharpe = (mean_r / var_r.sqrt()) * ANNUALIZATION_SESSIONS.sqrt()
    return _quantize_money(sharpe)


def _quantize_price(value: Decimal) -> Decimal:
    return value.quantize(PRICE_PRECISION, rounding=ROUND_HALF_UP)


def _quantize_money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_PRECISION, rounding=ROUND_HALF_UP)


def _quantize_rate(value: Decimal) -> Decimal:
    return value.quantize(RATE_PRECISION, rounding=ROUND_HALF_UP)
