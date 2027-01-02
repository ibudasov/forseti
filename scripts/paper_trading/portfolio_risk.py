"""Pure domain logic for live portfolio risk snapshots, caps, slot ranking, and HWM persistence."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from scripts.paper_trading.models import (
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperOrderLeg,
    PaperPosition,
    PortfolioRiskConfig,
    PortfolioRiskSnapshot,
    SectorRiskSummary,
    SlotRankingMode,
    TradeSignal,
    format_decimal,
    redact_public_text,
)
from scripts.paper_trading.planner import scale_order_plan

_STOP_ORDER_TYPES: frozenset[str] = frozenset({"stop", "stop_limit"})
_TERMINAL_LEG_STATUSES: frozenset[str] = frozenset(
    {"canceled", "cancelled", "expired", "replaced", "rejected", "filled"}
)
_OrderLegLike = PaperOrder | PaperOrderLeg


@dataclass(frozen=True)
class SlotCandidate:
    """Eligible trade candidate prepared for deterministic slot ranking and portfolio gating."""

    index: int
    signal: TradeSignal
    plan: BracketOrderPlan
    sector_tag: str
    ranking_score: Decimal


@dataclass(frozen=True)
class SlotDecision:
    """Outcome of applying portfolio-level risk gates to one candidate slot."""

    admitted: bool
    plan: BracketOrderPlan
    skip_reason: str | None = None
    skip_detail: str | None = None
    drawdown_throttle_applied: bool = False
    candidate_heat_usd: Decimal = Decimal("0")


@dataclass
class PortfolioAllocationTracker:
    """Mutable portfolio allocation tracker across a ranked candidate batch."""

    equity: Decimal | None
    peak_equity: Decimal
    drawdown_usd: Decimal
    drawdown_pct: Decimal
    throttle_active: bool
    throttle_mode: str
    phase1_drawdown_cap_eur: Decimal
    open_positions_count: int
    open_entry_orders_count: int
    active_slots_count: int
    open_positions_heat_usd: Decimal
    open_orders_heat_usd: Decimal
    current_heat_usd: Decimal
    sector_open_positions: dict[str, int]
    sector_open_orders: dict[str, int]
    sector_slots: dict[str, int]
    sector_heat_usd: dict[str, Decimal]
    unbracketed_positions: tuple[str, ...] = ()
    unbracketed_orders: tuple[str, ...] = ()
    fx_usd_per_eur: Decimal = Decimal("1")

    @classmethod
    def from_snapshot(
        cls,
        snapshot: PortfolioRiskSnapshot | None,
        *,
        config: PortfolioRiskConfig,
        fx_usd_per_eur: Decimal | None = None,
    ) -> PortfolioAllocationTracker:
        """Initialize tracker from a live broker snapshot, or empty batch state when broker is None."""
        resolved_fx = _resolve_fx_usd_per_eur(fx_usd_per_eur)
        if snapshot is None:
            return cls(
                equity=None,
                peak_equity=Decimal("0"),
                drawdown_usd=Decimal("0"),
                drawdown_pct=Decimal("0"),
                throttle_active=False,
                throttle_mode=config.drawdown_throttle_mode,
                phase1_drawdown_cap_eur=config.phase1_drawdown_cap_eur,
                open_positions_count=0,
                open_entry_orders_count=0,
                active_slots_count=0,
                open_positions_heat_usd=Decimal("0"),
                open_orders_heat_usd=Decimal("0"),
                current_heat_usd=Decimal("0"),
                sector_open_positions={},
                sector_open_orders={},
                sector_slots={},
                sector_heat_usd={},
                fx_usd_per_eur=resolved_fx,
            )
        return cls(
            equity=snapshot.equity_usd,
            peak_equity=snapshot.peak_equity_usd,
            drawdown_usd=snapshot.drawdown_usd,
            drawdown_pct=snapshot.drawdown_pct,
            throttle_active=snapshot.drawdown_throttle_active,
            throttle_mode=snapshot.drawdown_throttle_mode,
            phase1_drawdown_cap_eur=snapshot.phase1_drawdown_cap_eur,
            open_positions_count=snapshot.open_positions_count,
            open_entry_orders_count=snapshot.open_entry_orders_count,
            active_slots_count=snapshot.active_slots_count,
            open_positions_heat_usd=snapshot.open_positions_heat_usd,
            open_orders_heat_usd=snapshot.open_orders_heat_usd,
            current_heat_usd=snapshot.total_heat_usd,
            sector_open_positions={k: v.open_positions for k, v in snapshot.by_sector.items()},
            sector_open_orders={k: v.open_entry_orders for k, v in snapshot.by_sector.items()},
            sector_slots={k: v.active_slots for k, v in snapshot.by_sector.items()},
            sector_heat_usd={k: v.heat_usd for k, v in snapshot.by_sector.items()},
            unbracketed_positions=snapshot.unbracketed_positions,
            unbracketed_orders=snapshot.unbracketed_orders,
            fx_usd_per_eur=resolved_fx,
        )

    def record_accepted(self, *, sector_tag: str, candidate_heat_usd: Decimal) -> None:
        """Consume one slot and add candidate stop-risk heat to totals and sector aggregates."""
        self.active_slots_count += 1
        self.open_entry_orders_count += 1
        self.open_orders_heat_usd += candidate_heat_usd
        self.current_heat_usd += candidate_heat_usd
        self.sector_slots[sector_tag] = self.sector_slots.get(sector_tag, 0) + 1
        self.sector_open_orders[sector_tag] = self.sector_open_orders.get(sector_tag, 0) + 1
        self.sector_heat_usd[sector_tag] = self.sector_heat_usd.get(sector_tag, Decimal("0")) + candidate_heat_usd

    def to_snapshot(self) -> PortfolioRiskSnapshot | None:
        """Build a redacted PortfolioRiskSnapshot from current tracker state (None if equity unknown)."""
        if self.equity is None:
            return None
        equity = self.equity
        total_heat_pct = (self.current_heat_usd / equity) if equity > 0 else Decimal("0")
        all_sectors = set(self.sector_open_positions) | set(self.sector_open_orders) | set(self.sector_slots)
        by_sector: dict[str, SectorRiskSummary] = {}
        for sector in sorted(all_sectors):
            heat_usd = self.sector_heat_usd.get(sector, Decimal("0"))
            by_sector[sector] = SectorRiskSummary(
                sector_tag=sector,
                open_positions=self.sector_open_positions.get(sector, 0),
                open_entry_orders=self.sector_open_orders.get(sector, 0),
                active_slots=self.sector_slots.get(sector, 0),
                heat_usd=heat_usd,
                heat_pct=(heat_usd / equity) if equity > 0 else Decimal("0"),
            )
        exceeds_phase1 = _exceeds_phase1_cap(
            drawdown_usd=self.drawdown_usd,
            heat_usd=self.current_heat_usd,
            phase1_drawdown_cap_eur=self.phase1_drawdown_cap_eur,
            fx_usd_per_eur=self.fx_usd_per_eur,
        )
        return PortfolioRiskSnapshot(
            equity_usd=equity,
            peak_equity_usd=self.peak_equity,
            drawdown_usd=self.drawdown_usd,
            drawdown_pct=self.drawdown_pct,
            drawdown_throttle_active=self.throttle_active,
            drawdown_throttle_mode=self.throttle_mode,
            phase1_drawdown_cap_eur=self.phase1_drawdown_cap_eur,
            exceeds_phase1_cap=exceeds_phase1,
            open_positions_count=self.open_positions_count,
            open_entry_orders_count=self.open_entry_orders_count,
            active_slots_count=self.active_slots_count,
            open_positions_heat_usd=self.open_positions_heat_usd,
            open_orders_heat_usd=self.open_orders_heat_usd,
            total_heat_usd=self.current_heat_usd,
            total_heat_pct=total_heat_pct,
            unbracketed_positions=self.unbracketed_positions,
            unbracketed_orders=self.unbracketed_orders,
            by_sector=by_sector,
        )


def load_hwm_state(path: Path) -> Decimal | None:
    """Load persisted peak equity from JSON file; fail loudly on corrupt or invalid contents."""
    if not path.exists():
        return None
    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(
            f"Unable to read equity high-water-mark file {redact_public_text(str(path))}: "
            f"{redact_public_text(str(exc))}"
        ) from exc

    if not isinstance(payload, dict) or "peak_equity" not in payload:
        raise ValueError(
            f"Invalid equity high-water-mark state in {redact_public_text(str(path))}: missing peak_equity."
        )
    peak_equity = _parse_decimal(payload.get("peak_equity"))
    if peak_equity is None or peak_equity <= 0:
        raise ValueError(
            f"Invalid peak_equity in {redact_public_text(str(path))}: must be a positive finite decimal."
        )
    return peak_equity


def save_hwm_state(path: Path, peak_equity: Decimal) -> None:
    """Atomically persist redacted equity high-water-mark JSON state via temp file + os.replace."""
    if not peak_equity.is_finite() or peak_equity <= 0:
        raise ValueError(f"peak_equity must be a positive finite decimal; got {peak_equity!r}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "peak_equity": f"{peak_equity:.2f}",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    encoded = json.dumps(payload, indent=2) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".hwm-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Failed to write equity high-water-mark file {redact_public_text(str(path))}: "
            f"{redact_public_text(str(exc))}"
        ) from exc


def build_portfolio_risk_snapshot(
    *,
    account: PaperAccount,
    positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    config: PortfolioRiskConfig,
    sector_by_ticker: Mapping[str, str] | None = None,
    stored_hwm: Decimal | None = None,
    fx_usd_per_eur: Decimal | None = None,
) -> tuple[PortfolioRiskSnapshot, tuple[str, ...]]:
    """Compute live broker-backed portfolio heat, per-sector exposure, and drawdown snapshot."""
    resolved_hwm = _resolve_stored_hwm(config, stored_hwm=stored_hwm)
    equity = account.equity if account.equity > 0 else account.portfolio_value
    peak_equity = _compute_peak_equity(
        equity=equity,
        last_equity=account.last_equity,
        stored_hwm=resolved_hwm,
        override=config.peak_equity_override_usd,
    )
    drawdown_usd = max(Decimal("0"), peak_equity - equity)
    drawdown_pct = (drawdown_usd / peak_equity) if peak_equity > 0 else Decimal("0")
    throttle_active = _is_drawdown_throttle_active(config, drawdown_usd=drawdown_usd, drawdown_pct=drawdown_pct)

    active_positions, short_symbols, positions_by_symbol, entry_orders = _partition_positions_and_orders(
        positions=positions,
        open_orders=open_orders,
    )
    sector_map = {k.upper(): v for k, v in (sector_by_ticker or {}).items()}
    notes: list[str] = []
    pos_heat, unbracketed_positions, sector_pos_counts, sector_pos_heat, pos_sectors = _accumulate_positions(
        active_positions=active_positions,
        open_orders=open_orders,
        fallback_pct=config.unbracketed_stop_fallback_pct,
        sector_map=sector_map,
    )
    ord_heat, unbracketed_orders, sector_ord_counts, sector_ord_heat, ord_sectors = _accumulate_orders(
        entry_orders=entry_orders,
        all_open_orders=open_orders,
        positions_by_symbol=positions_by_symbol,
        equity=equity,
        fallback_pct=config.unbracketed_stop_fallback_pct,
        sector_map=sector_map,
        notes=notes,
    )

    total_heat_usd = pos_heat + ord_heat
    total_heat_pct = (total_heat_usd / equity) if equity > 0 else Decimal("0")
    active_slots_count = _count_active_slots(active_positions, entry_orders)
    by_sector = _build_sector_summaries(
        equity=equity,
        sector_pos_counts=sector_pos_counts,
        sector_ord_counts=sector_ord_counts,
        sector_pos_heat=sector_pos_heat,
        sector_ord_heat=sector_ord_heat,
        pos_sectors=pos_sectors,
        ord_sectors=ord_sectors,
    )
    exceeds_phase1 = _exceeds_phase1_cap(
        drawdown_usd=drawdown_usd,
        heat_usd=total_heat_usd,
        phase1_drawdown_cap_eur=config.phase1_drawdown_cap_eur,
        fx_usd_per_eur=_resolve_fx_usd_per_eur(fx_usd_per_eur),
    )
    snapshot = PortfolioRiskSnapshot(
        equity_usd=equity,
        peak_equity_usd=peak_equity,
        drawdown_usd=drawdown_usd,
        drawdown_pct=drawdown_pct,
        drawdown_throttle_active=throttle_active,
        drawdown_throttle_mode=config.drawdown_throttle_mode,
        phase1_drawdown_cap_eur=config.phase1_drawdown_cap_eur,
        exceeds_phase1_cap=exceeds_phase1,
        open_positions_count=len(active_positions),
        open_entry_orders_count=len(entry_orders),
        active_slots_count=active_slots_count,
        open_positions_heat_usd=pos_heat,
        open_orders_heat_usd=ord_heat,
        total_heat_usd=total_heat_usd,
        total_heat_pct=total_heat_pct,
        unbracketed_positions=tuple(dict.fromkeys(unbracketed_positions)),
        unbracketed_orders=tuple(dict.fromkeys(unbracketed_orders)),
        by_sector=by_sector,
    )
    return snapshot, tuple(notes)


def _resolve_stored_hwm(config: PortfolioRiskConfig, *, stored_hwm: Decimal | None) -> Decimal | None:
    if stored_hwm is not None:
        return stored_hwm
    if config.hwm_state_path is not None:
        return load_hwm_state(config.hwm_state_path)
    return None


def _compute_peak_equity(
    *,
    equity: Decimal,
    last_equity: Decimal | None,
    stored_hwm: Decimal | None,
    override: Decimal | None,
) -> Decimal:
    candidates = [equity]
    for extra in (last_equity, stored_hwm, override):
        if extra is not None:
            candidates.append(extra)
    return max(candidates)


def _partition_positions_and_orders(
    *,
    positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
) -> tuple[list[PaperPosition], set[str], dict[str, PaperPosition], list[PaperOrder]]:
    active_positions = [pos for pos in positions if pos.qty != 0]
    short_symbols = {pos.symbol.upper() for pos in active_positions if _is_short_position(pos)}
    positions_by_symbol = {pos.symbol.upper(): pos for pos in active_positions}
    entry_orders = [order for order in open_orders if _is_open_entry_order(order, short_symbols=short_symbols)]
    return active_positions, short_symbols, positions_by_symbol, entry_orders


def _count_active_slots(
    active_positions: Sequence[PaperPosition],
    entry_orders: Sequence[PaperOrder],
) -> int:
    active_symbols = {pos.symbol.upper() for pos in active_positions}
    for order in entry_orders:
        active_symbols.add(order.symbol.upper())
    return len(active_symbols)


def compute_plan_heat_usd(plan: BracketOrderPlan) -> Decimal:
    """Compute incremental stop-loss risk USD for a validated bracket order plan."""
    return Decimal(plan.qty) * max(Decimal("0"), plan.limit_price - plan.stop_loss_price)


def compute_candidate_ranking_score(
    signal: TradeSignal,
    plan: BracketOrderPlan,
    mode: SlotRankingMode,
) -> Decimal:
    """Compute deterministic slot-ranking score for a candidate signal."""
    effective_rr = _effective_risk_reward(signal, plan)
    effective_conf = (
        signal.confidence
        if signal.confidence is not None and signal.confidence.is_finite()
        else Decimal("0")
    )
    if mode == "confidence_desc":
        return effective_conf
    if mode == "risk_reward_desc":
        return effective_rr
    if mode == "cross_sectional_rs":
        if signal.ranking_score is not None and signal.ranking_score.is_finite():
            return signal.ranking_score
        return Decimal("0")
    if signal.ranking_score is not None and signal.ranking_score.is_finite():
        return signal.ranking_score
    return effective_rr * effective_conf


def rank_trade_candidates(
    candidates: Sequence[SlotCandidate],
    mode: SlotRankingMode,
) -> list[SlotCandidate]:
    """Deterministically rank eligible candidates according to SlotRankingMode."""
    if mode == "input_order":
        return list(candidates)
    return sorted(candidates, key=lambda cand: _candidate_sort_key(cand, mode))


def evaluate_portfolio_slot(
    candidate: SlotCandidate,
    *,
    tracker: PortfolioAllocationTracker,
    config: PortfolioRiskConfig,
) -> SlotDecision:
    """Evaluate drawdown throttle, position cap, sector cap, and portfolio heat cap in precedence order."""
    plan = candidate.plan
    drawdown_applied = False

    if tracker.equity is not None and tracker.throttle_active:
        throttle_decision = _apply_drawdown_throttle(plan, config=config)
        if not throttle_decision.admitted:
            return throttle_decision
        plan = throttle_decision.plan
        drawdown_applied = throttle_decision.drawdown_throttle_applied

    candidate_heat = compute_plan_heat_usd(plan)

    if config.max_open_positions is not None and tracker.active_slots_count + 1 > config.max_open_positions:
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="max_open_positions_reached",
            skip_detail=(
                f"Active portfolio slots ({tracker.active_slots_count}) already at max_open_positions="
                f"{config.max_open_positions}."
            ),
            drawdown_throttle_applied=drawdown_applied,
            candidate_heat_usd=candidate_heat,
        )

    sector_decision = _check_sector_caps(
        candidate.sector_tag,
        plan=plan,
        candidate_heat=candidate_heat,
        tracker=tracker,
        config=config,
        drawdown_applied=drawdown_applied,
    )
    if sector_decision is not None:
        return sector_decision

    heat_decision = _check_portfolio_heat_cap(
        plan=plan,
        candidate_heat=candidate_heat,
        tracker=tracker,
        config=config,
        drawdown_applied=drawdown_applied,
    )
    if heat_decision is not None:
        return heat_decision

    return SlotDecision(
        admitted=True,
        plan=plan,
        drawdown_throttle_applied=drawdown_applied,
        candidate_heat_usd=candidate_heat,
    )


def _resolve_fx_usd_per_eur(fx_usd_per_eur: Decimal | None) -> Decimal:
    if fx_usd_per_eur is not None and fx_usd_per_eur.is_finite() and fx_usd_per_eur > 0:
        return fx_usd_per_eur
    return Decimal("1")


def _exceeds_phase1_cap(
    *,
    drawdown_usd: Decimal,
    heat_usd: Decimal,
    phase1_drawdown_cap_eur: Decimal,
    fx_usd_per_eur: Decimal,
) -> bool:
    phase1_cap_usd = phase1_drawdown_cap_eur * _resolve_fx_usd_per_eur(fx_usd_per_eur)
    return drawdown_usd > phase1_cap_usd or heat_usd > phase1_cap_usd


def to_backtest_strategy_config_dict(
    config: PortfolioRiskConfig | None,
    *,
    fx_usd_per_eur: Decimal | None = None,
) -> dict[str, Any] | None:
    """Map active PortfolioRiskConfig to BacktestStrategyConfig JSON dict (None if uncapped)."""
    if config is None or not config.has_active_governance:
        return None
    drawdown_throttle_eur: Decimal | None = None
    if config.drawdown_throttle_usd is not None:
        resolved_fx = _resolve_fx_usd_per_eur(fx_usd_per_eur)
        drawdown_throttle_eur = (
            (config.drawdown_throttle_usd / resolved_fx).quantize(Decimal("0.01"))
            if resolved_fx != Decimal("1")
            else config.drawdown_throttle_usd
        )
    payload: dict[str, Any] = {
        "phase1_max_drawdown_cap_eur": str(config.phase1_drawdown_cap_eur),
        "max_portfolio_heat_pct": str(config.max_portfolio_heat_pct) if config.max_portfolio_heat_pct is not None else None,
        "max_positions_per_sector": config.max_positions_per_sector,
        "max_sector_heat_pct": str(config.max_sector_heat_pct) if config.max_sector_heat_pct is not None else None,
        "max_open_positions": config.max_open_positions,
        "drawdown_throttle_pct": str(config.drawdown_throttle_pct) if config.drawdown_throttle_pct is not None else None,
        "drawdown_throttle_eur": str(drawdown_throttle_eur) if drawdown_throttle_eur is not None else None,
        "drawdown_throttle_mode": config.drawdown_throttle_mode,
        "drawdown_risk_multiplier": str(config.drawdown_risk_multiplier),
    }
    if config.slot_ranking != "input_order":
        effective_slot_ranking = (
            "cross_sectional_rs"
            if config.enable_312_ranking and config.slot_ranking == "risk_reward_x_confidence"
            else config.slot_ranking
        )
        payload["slot_ranking"] = effective_slot_ranking
    return payload


def _is_drawdown_throttle_active(
    config: PortfolioRiskConfig,
    *,
    drawdown_usd: Decimal,
    drawdown_pct: Decimal,
) -> bool:
    if config.drawdown_throttle_pct is not None and drawdown_pct >= config.drawdown_throttle_pct:
        return True
    if config.drawdown_throttle_usd is not None and drawdown_usd >= config.drawdown_throttle_usd:
        return True
    return False


def _is_short_position(pos: PaperPosition) -> bool:
    return pos.side.strip().lower() == "short" or pos.qty < 0


def _is_open_entry_order(order: PaperOrder, *, short_symbols: set[str]) -> bool:
    if order.side.strip().lower() != "buy":
        return False
    if order.symbol.upper() in short_symbols:
        return False
    return _order_remaining_qty(order) > 0


def _order_remaining_qty(order: PaperOrder) -> Decimal:
    qty = _parse_decimal(order.qty) or Decimal("0")
    filled = _parse_decimal(order.filled_qty) or Decimal("0")
    return max(Decimal("0"), qty - filled)


def _leg_remaining_qty(leg: _OrderLegLike, *, parent_remaining_qty: Decimal) -> Decimal:
    if leg.status.strip().lower() in _TERMINAL_LEG_STATUSES:
        return Decimal("0")
    if not leg.qty or not leg.qty.strip():
        return parent_remaining_qty
    qty = _parse_decimal(leg.qty)
    if qty is None:
        return Decimal("0")
    filled = _parse_decimal(leg.filled_qty) or Decimal("0")
    return max(Decimal("0"), qty - filled)


def _collect_protective_stop_legs(
    symbol: str,
    *,
    protective_side: str,
    open_orders: Sequence[PaperOrder],
) -> list[tuple[Decimal, Decimal]]:
    legs: list[tuple[Decimal, Decimal]] = []
    target = symbol.upper()
    for order in open_orders:
        if order.symbol.upper() != target:
            continue
        _append_order_protective_stops(order, protective_side=protective_side, legs=legs)
    return legs


def _append_order_protective_stops(
    order: PaperOrder,
    *,
    protective_side: str,
    legs: list[tuple[Decimal, Decimal]],
) -> None:
    parent_remaining = _order_remaining_qty(order)
    if _is_matching_top_level_stop(order, protective_side=protective_side):
        stop_px = _parse_decimal(order.stop_price)
        if stop_px is not None and stop_px > 0 and parent_remaining > 0:
            legs.append((stop_px, parent_remaining))

    same_side = order.side.strip().lower() == protective_side
    parent_filled = _parse_decimal(order.filled_qty) or Decimal("0")
    if not same_side and parent_filled <= 0:
        return

    default_qty = parent_remaining if same_side else parent_filled
    for leg in order.legs:
        if leg.side.strip().lower() != protective_side:
            continue
        stop_px = _parse_decimal(leg.stop_price)
        leg_remaining = _leg_remaining_qty(leg, parent_remaining_qty=default_qty)
        effective_qty = leg_remaining if same_side else min(leg_remaining, parent_filled)
        if stop_px is not None and stop_px > 0 and effective_qty > 0:
            legs.append((stop_px, effective_qty))


def _is_matching_top_level_stop(order: PaperOrder, *, protective_side: str) -> bool:
    return (
        order.side.strip().lower() == protective_side
        and order.order_type.strip().lower() in _STOP_ORDER_TYPES
    )


def _position_reference_price(pos: PaperPosition, *, is_short: bool) -> Decimal:
    candidates = [p for p in (pos.avg_entry_price, pos.current_price) if p > 0]
    if not candidates:
        return Decimal("0")
    return min(candidates) if is_short else max(candidates)


def _compute_position_heat(
    pos: PaperPosition,
    *,
    open_orders: Sequence[PaperOrder],
    fallback_pct: Decimal,
) -> tuple[Decimal, bool]:
    is_short = _is_short_position(pos)
    abs_qty = abs(pos.qty)
    protective_side = "buy" if is_short else "sell"
    stop_legs = _collect_protective_stop_legs(
        pos.symbol,
        protective_side=protective_side,
        open_orders=open_orders,
    )
    ref_price = _position_reference_price(pos, is_short=is_short)
    total_stop_qty = sum((qty for _, qty in stop_legs), Decimal("0"))
    covered_qty = min(abs_qty, total_stop_qty)
    uncovered_qty = max(Decimal("0"), abs_qty - covered_qty)

    covered_heat = Decimal("0")
    if covered_qty > 0:
        stop_prices = [px for px, _ in stop_legs]
        active_stop = max(stop_prices) if is_short else min(stop_prices)
        stop_risk = max(Decimal("0"), active_stop - ref_price) if is_short else max(Decimal("0"), ref_price - active_stop)
        covered_heat = covered_qty * stop_risk

    uncovered_heat = Decimal("0")
    if uncovered_qty > 0:
        total_notional = abs(pos.market_value) if abs(pos.market_value) > 0 else abs_qty * ref_price
        uncovered_notional = total_notional * (uncovered_qty / abs_qty)
        uncovered_heat = uncovered_notional * fallback_pct

    return covered_heat + uncovered_heat, uncovered_qty > 0


def _accumulate_positions(
    *,
    active_positions: Sequence[PaperPosition],
    open_orders: Sequence[PaperOrder],
    fallback_pct: Decimal,
    sector_map: Mapping[str, str],
) -> tuple[Decimal, list[str], dict[str, int], dict[str, Decimal], dict[str, set[str]]]:
    total_heat = Decimal("0")
    unbracketed: list[str] = []
    sector_counts: dict[str, int] = defaultdict(int)
    sector_heat: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    sector_symbols: dict[str, set[str]] = defaultdict(set)

    for pos in active_positions:
        symbol = pos.symbol.upper()
        sector = sector_map.get(symbol, "unknown")
        heat, is_unbracketed = _compute_position_heat(pos, open_orders=open_orders, fallback_pct=fallback_pct)
        total_heat += heat
        if is_unbracketed:
            unbracketed.append(symbol)
        sector_counts[sector] += 1
        sector_heat[sector] += heat
        sector_symbols[sector].add(symbol)

    return total_heat, unbracketed, sector_counts, sector_heat, sector_symbols


def _resolve_order_entry_price(
    order: PaperOrder,
    *,
    positions_by_symbol: Mapping[str, PaperPosition],
) -> Decimal | None:
    for raw in (order.limit_price, order.stop_price):
        parsed = _parse_decimal(raw)
        if parsed is not None and parsed > 0:
            return parsed
    pos = positions_by_symbol.get(order.symbol.upper())
    if pos is not None:
        for candidate in (pos.current_price, pos.avg_entry_price):
            if candidate > 0:
                return candidate
    return None


def _resolve_order_stop_price(
    order: PaperOrder,
    *,
    all_open_orders: Sequence[PaperOrder],
    has_open_position: bool,
) -> Decimal | None:
    leg_stops = _collect_leg_sell_stops(order.legs)
    if leg_stops:
        return min(leg_stops)
    if has_open_position:
        return None
    target = order.symbol.upper()
    standalone_stops = _collect_standalone_sell_stops(target, all_open_orders=all_open_orders)
    return min(standalone_stops) if standalone_stops else None


def _collect_leg_sell_stops(legs: Sequence[_OrderLegLike]) -> list[Decimal]:
    stops: list[Decimal] = []
    for leg in legs:
        if leg.side.strip().lower() != "sell" or not _has_remaining_leg_qty(leg):
            continue
        stop_px = _parse_decimal(leg.stop_price)
        if stop_px is not None and stop_px > 0:
            stops.append(stop_px)
    return stops


def _has_remaining_leg_qty(leg: _OrderLegLike) -> bool:
    if leg.status.strip().lower() in _TERMINAL_LEG_STATUSES:
        return False
    if not leg.qty or not leg.qty.strip():
        return True
    qty = _parse_decimal(leg.qty)
    if qty is None:
        return False
    filled = _parse_decimal(leg.filled_qty) or Decimal("0")
    return qty - filled > 0


def _collect_standalone_sell_stops(target: str, *, all_open_orders: Sequence[PaperOrder]) -> list[Decimal]:
    stops: list[Decimal] = []
    for candidate in all_open_orders:
        if candidate.symbol.upper() != target:
            continue
        if not _is_matching_top_level_stop(candidate, protective_side="sell") or _order_remaining_qty(candidate) <= 0:
            continue
        stop_px = _parse_decimal(candidate.stop_price)
        if stop_px is not None and stop_px > 0:
            stops.append(stop_px)
    return stops


def _compute_order_heat(
    order: PaperOrder,
    *,
    all_open_orders: Sequence[PaperOrder],
    positions_by_symbol: Mapping[str, PaperPosition],
    equity: Decimal,
    fallback_pct: Decimal,
    notes: list[str],
) -> tuple[Decimal, bool]:
    remaining_qty = _order_remaining_qty(order)
    symbol = order.symbol.upper()
    entry_px = _resolve_order_entry_price(order, positions_by_symbol=positions_by_symbol)
    stop_px = _resolve_order_stop_price(
        order,
        all_open_orders=all_open_orders,
        has_open_position=symbol in positions_by_symbol,
    )
    if entry_px is not None and stop_px is not None and stop_px > 0:
        return remaining_qty * max(Decimal("0"), entry_px - stop_px), False
    if entry_px is not None:
        return remaining_qty * entry_px * fallback_pct, True
    notes.append(f"unpriced_open_order:{symbol}")
    fallback_heat = (equity * fallback_pct) if equity > 0 else Decimal("0")
    return fallback_heat, True


def _accumulate_orders(
    *,
    entry_orders: Sequence[PaperOrder],
    all_open_orders: Sequence[PaperOrder],
    positions_by_symbol: Mapping[str, PaperPosition],
    equity: Decimal,
    fallback_pct: Decimal,
    sector_map: Mapping[str, str],
    notes: list[str],
) -> tuple[Decimal, list[str], dict[str, int], dict[str, Decimal], dict[str, set[str]]]:
    total_heat = Decimal("0")
    unbracketed: list[str] = []
    sector_counts: dict[str, int] = defaultdict(int)
    sector_heat: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    sector_symbols: dict[str, set[str]] = defaultdict(set)

    for order in entry_orders:
        symbol = order.symbol.upper()
        sector = sector_map.get(symbol, "unknown")
        heat, is_unbracketed = _compute_order_heat(
            order,
            all_open_orders=all_open_orders,
            positions_by_symbol=positions_by_symbol,
            equity=equity,
            fallback_pct=fallback_pct,
            notes=notes,
        )
        total_heat += heat
        if is_unbracketed:
            unbracketed.append(symbol)
        sector_counts[sector] += 1
        sector_heat[sector] += heat
        sector_symbols[sector].add(symbol)

    return total_heat, unbracketed, sector_counts, sector_heat, sector_symbols


def _build_sector_summaries(
    *,
    equity: Decimal,
    sector_pos_counts: Mapping[str, int],
    sector_ord_counts: Mapping[str, int],
    sector_pos_heat: Mapping[str, Decimal],
    sector_ord_heat: Mapping[str, Decimal],
    pos_sectors: Mapping[str, set[str]],
    ord_sectors: Mapping[str, set[str]],
) -> dict[str, SectorRiskSummary]:
    sectors = set(sector_pos_counts) | set(sector_ord_counts)
    summaries: dict[str, SectorRiskSummary] = {}
    for sector in sorted(sectors):
        active_symbols = pos_sectors.get(sector, set()) | ord_sectors.get(sector, set())
        heat_usd = sector_pos_heat.get(sector, Decimal("0")) + sector_ord_heat.get(sector, Decimal("0"))
        summaries[sector] = SectorRiskSummary(
            sector_tag=sector,
            open_positions=sector_pos_counts.get(sector, 0),
            open_entry_orders=sector_ord_counts.get(sector, 0),
            active_slots=len(active_symbols),
            heat_usd=heat_usd,
            heat_pct=(heat_usd / equity) if equity > 0 else Decimal("0"),
        )
    return summaries


def _effective_risk_reward(signal: TradeSignal, plan: BracketOrderPlan) -> Decimal:
    if signal.risk_reward is not None:
        return signal.risk_reward
    risk_per_share = plan.limit_price - plan.stop_loss_price
    if risk_per_share <= 0:
        return Decimal("0")
    return (plan.take_profit_price - plan.limit_price) / risk_per_share


def _candidate_sort_key(cand: SlotCandidate, mode: SlotRankingMode) -> tuple[Any, ...]:
    effective_rr = _effective_risk_reward(cand.signal, cand.plan)
    effective_conf = cand.signal.confidence if cand.signal.confidence is not None else Decimal("0")
    if mode == "confidence_desc":
        return (-effective_conf, -effective_rr, cand.plan.symbol)
    if mode == "risk_reward_desc":
        return (-effective_rr, -effective_conf, cand.plan.symbol)
    if mode == "ticker_asc":
        return (cand.plan.symbol,)
    return (-cand.ranking_score, -effective_rr, -effective_conf, cand.plan.symbol)


def _apply_drawdown_throttle(
    plan: BracketOrderPlan,
    *,
    config: PortfolioRiskConfig,
) -> SlotDecision:
    pre_heat = compute_plan_heat_usd(plan)
    if config.drawdown_throttle_mode == "halt":
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="drawdown_throttle_active",
            skip_detail="Drawdown throttle active in 'halt' mode; new entries paused.",
            drawdown_throttle_applied=False,
            candidate_heat_usd=pre_heat,
        )
    scaled_plan = scale_order_plan(plan, multiplier=config.drawdown_risk_multiplier, id_suffix="dd")
    if scaled_plan is None:
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="drawdown_throttle_active",
            skip_detail=(
                f"Drawdown throttle 'scale_risk' (x{format_decimal(config.drawdown_risk_multiplier)}) "
                f"reduced qty={plan.qty} below 1 whole share."
            ),
            drawdown_throttle_applied=False,
            candidate_heat_usd=pre_heat,
        )
    return SlotDecision(
        admitted=True,
        plan=scaled_plan,
        drawdown_throttle_applied=True,
        candidate_heat_usd=compute_plan_heat_usd(scaled_plan),
    )


def _check_sector_caps(
    sector: str,
    *,
    plan: BracketOrderPlan,
    candidate_heat: Decimal,
    tracker: PortfolioAllocationTracker,
    config: PortfolioRiskConfig,
    drawdown_applied: bool,
) -> SlotDecision | None:
    sector_slots = tracker.sector_slots.get(sector, 0)
    if config.max_positions_per_sector is not None and sector_slots + 1 > config.max_positions_per_sector:
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="sector_cap_reached",
            skip_detail=(
                f"Sector '{sector}' already has {sector_slots} active slot(s) "
                f"(max_positions_per_sector={config.max_positions_per_sector})."
            ),
            drawdown_throttle_applied=drawdown_applied,
            candidate_heat_usd=candidate_heat,
        )

    if tracker.equity is None or config.max_sector_heat_pct is None:
        return None
    sector_heat = tracker.sector_heat_usd.get(sector, Decimal("0")) + candidate_heat
    if tracker.equity <= 0 or (sector_heat / tracker.equity) > config.max_sector_heat_pct:
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="sector_cap_reached",
            skip_detail=(
                f"Sector '{sector}' heat ${sector_heat:.2f} would exceed max_sector_heat_pct="
                f"{format_decimal(config.max_sector_heat_pct)}."
            ),
            drawdown_throttle_applied=drawdown_applied,
            candidate_heat_usd=candidate_heat,
        )
    return None


def _check_portfolio_heat_cap(
    *,
    plan: BracketOrderPlan,
    candidate_heat: Decimal,
    tracker: PortfolioAllocationTracker,
    config: PortfolioRiskConfig,
    drawdown_applied: bool,
) -> SlotDecision | None:
    if tracker.equity is None or config.max_portfolio_heat_pct is None:
        return None
    projected_heat = tracker.current_heat_usd + candidate_heat
    if tracker.equity <= 0 or (projected_heat / tracker.equity) > config.max_portfolio_heat_pct:
        return SlotDecision(
            admitted=False,
            plan=plan,
            skip_reason="portfolio_heat_cap_reached",
            skip_detail=(
                f"Projected portfolio heat ${projected_heat:.2f} would exceed max_portfolio_heat_pct="
                f"{format_decimal(config.max_portfolio_heat_pct)}."
            ),
            drawdown_throttle_applied=drawdown_applied,
            candidate_heat_usd=candidate_heat,
        )
    return None


def _parse_decimal(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        parsed = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None
