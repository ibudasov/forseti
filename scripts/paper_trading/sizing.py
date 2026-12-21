"""Shared broker-equity sizing sync and saved-signal mismatch validation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from scripts.paper_trading.alpaca_client import AlpacaApiError
from scripts.paper_trading.forseti_client import ForsetiApiError
from scripts.paper_trading.models import TradeSignal, redact_public_text
from scripts.paper_trading.planner import compute_whole_shares

SIZING_MISMATCH_REL_THRESHOLD = Decimal("0.20")
DEFAULT_RISK_PCT = Decimal("0.01")
PHASE1_MAX_RISK_EUR = Decimal("1000.0")


def fetch_account_equity(broker: Any, notes: list[str]) -> Decimal | None:
    """Fetch positive Alpaca account equity in USD, recording a redacted note on error."""
    if broker is None:
        return None
    try:
        account = broker.get_account()
    except AlpacaApiError as exc:
        notes.append(f"Equity sync skipped (broker error): {redact_public_text(str(exc))}")
        return None
    return account.equity if account.equity > 0 else None


def resolve_fx_rate(
    *,
    forseti: Any,
    account_equity: Decimal | None,
    fx_usd_per_eur: float | None,
    notes: list[str],
) -> Decimal | None:
    """Resolve USD-per-EUR FX rate from explicit override or Forseti GET /macro/latest."""
    if fx_usd_per_eur is not None:
        if fx_usd_per_eur > 0:
            return Decimal(str(fx_usd_per_eur))
        notes.append("Ignoring non-positive --fx-usd-per-eur override.")
        return None
    if account_equity is None or forseti is None:
        return None
    return _fetch_macro_fx(forseti, notes=notes)


def _fetch_macro_fx(forseti: Any, *, notes: list[str]) -> Decimal | None:
    macro_fn = getattr(forseti, "get_latest_macro", None)
    if not callable(macro_fn):
        return None
    try:
        macro = macro_fn()
    except (ForsetiApiError, httpx.HTTPError) as exc:
        if not (isinstance(exc, ForsetiApiError) and exc.status_code == 404):
            notes.append(f"Macro FX lookup failed: {redact_public_text(str(exc))}")
        return None
    eur_usd = getattr(macro, "eur_usd", None)
    if isinstance(eur_usd, Decimal) and eur_usd.is_finite() and eur_usd > 0:
        return eur_usd
    return None


def extract_fx_from_payload(payload: Mapping[str, Any]) -> Decimal | None:
    """Extract a positive finite FX rate from a Forseti /screening or /analyze payload."""
    for key in ("fx_usd_per_eur", "fx_rate_eur_usd"):
        raw = payload.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            parsed = Decimal(str(raw))
        except (InvalidOperation, ValueError):
            continue
        if parsed.is_finite() and parsed > 0:
            return parsed
    return None


def build_sizing_kwargs(
    *,
    account_equity: Decimal | None,
    fx_usd_per_eur: Decimal | None,
    max_position_pct: float,
    risk_percentage: float | None,
) -> dict[str, float]:
    """Build optional Forseti sizing overrides from broker equity and FX."""
    kwargs: dict[str, float] = {}
    if account_equity is not None and fx_usd_per_eur is not None and fx_usd_per_eur > 0:
        account_size_eur = round(float(account_equity / fx_usd_per_eur), 2)
        if account_size_eur > 0:
            kwargs["account_size_eur"] = account_size_eur
            if max_position_pct > 0:
                kwargs["max_position_size_eur"] = round(account_size_eur * max_position_pct, 2)
    if risk_percentage is not None and risk_percentage > 0:
        kwargs["risk_percentage"] = risk_percentage
    return kwargs


def resolve_input_file_fx(
    *,
    signals: Sequence[TradeSignal],
    fx_usd_per_eur: float | None,
    forseti: Any,
    notes: list[str],
) -> Decimal | None:
    """Resolve FX for --input-file validation without hitting unconfigured API hosts."""
    if fx_usd_per_eur is not None:
        if fx_usd_per_eur > 0:
            return Decimal(str(fx_usd_per_eur))
        notes.append("Ignoring non-positive --fx-usd-per-eur override.")
        return None
    for signal in signals:
        if signal.status == "ok" and signal.decision == "trade":
            if signal.fx_usd_per_eur is not None and signal.fx_usd_per_eur > 0:
                return signal.fx_usd_per_eur
    if forseti is not None:
        return _fetch_macro_fx(forseti, notes=notes)
    return None


def validate_input_file_sizing(
    signals: Sequence[TradeSignal],
    *,
    broker: Any,
    execute: bool,
    allow_sizing_mismatch: bool,
    fx_usd_per_eur: float | None,
    risk_percentage: float | None,
    forseti: Any,
    notes: list[str],
) -> None:
    """Warn in dry-run or fail-closed on --execute when saved --input-file sizing mismatches broker equity."""
    trade_signals = [signal for signal in signals if signal.status == "ok" and signal.decision == "trade"]
    if broker is None or not trade_signals:
        return

    account_equity = fetch_account_equity(broker, notes)
    if account_equity is None:
        return

    resolved_fx = resolve_input_file_fx(
        signals=trade_signals,
        fx_usd_per_eur=fx_usd_per_eur,
        forseti=forseti,
        notes=notes,
    )
    if resolved_fx is None or resolved_fx <= 0:
        notes.append("sizing_basis_unverified: missing FX rate to compare payload sizing against broker equity.")
        return

    broker_equity_eur = (account_equity / resolved_fx).quantize(Decimal("0.01"))
    if broker_equity_eur <= 0:
        return

    for signal in trade_signals:
        _check_signal_sizing_basis(
            signal,
            broker_equity_eur=broker_equity_eur,
            resolved_fx=resolved_fx,
            execute=execute,
            allow_sizing_mismatch=allow_sizing_mismatch,
            risk_percentage=risk_percentage,
            notes=notes,
        )


def _check_signal_sizing_basis(
    signal: TradeSignal,
    *,
    broker_equity_eur: Decimal,
    resolved_fx: Decimal,
    execute: bool,
    allow_sizing_mismatch: bool,
    risk_percentage: float | None,
    notes: list[str],
) -> None:
    if signal.account_size_eur is not None:
        rel_diff = abs(signal.account_size_eur - broker_equity_eur) / broker_equity_eur
        if rel_diff <= SIZING_MISMATCH_REL_THRESHOLD:
            return
        message = (
            f"sizing_basis_mismatch: {signal.ticker} payload sized for €{signal.account_size_eur:.2f} "
            f"vs broker equity €{broker_equity_eur:.2f} ({rel_diff * Decimal('100'):.1f}% diff). "
            f"Run 'make paper-trade ticker={signal.ticker}' or re-query /analyze with "
            "account_size_eur & max_position_size_eur, or pass --allow-sizing-mismatch."
        )
        if execute and not allow_sizing_mismatch:
            raise ValueError(message)
        notes.append(message)
        return

    _warn_unverified_legacy_signal(
        signal,
        broker_equity_eur=broker_equity_eur,
        resolved_fx=resolved_fx,
        risk_percentage=risk_percentage,
        notes=notes,
    )


def _warn_unverified_legacy_signal(
    signal: TradeSignal,
    *,
    broker_equity_eur: Decimal,
    resolved_fx: Decimal,
    risk_percentage: float | None,
    notes: list[str],
) -> None:
    if signal.entry_range is None or signal.stop_loss is None:
        notes.append(f"sizing_basis_unverified: {signal.ticker} payload omits account_size_eur.")
        return

    entry_high = signal.entry_range[1]
    risk_per_share = entry_high - signal.stop_loss
    effective_fx = (
        signal.fx_usd_per_eur
        if (signal.fx_usd_per_eur is not None and signal.fx_usd_per_eur > 0)
        else resolved_fx
    )
    shares = compute_whole_shares(
        signal.position_size_eur,
        entry_high,
        shares=signal.shares,
        position_size_usd=signal.position_size_usd,
        fx_usd_per_eur=effective_fx,
    )
    if shares < 1 or risk_per_share <= 0:
        notes.append(f"sizing_basis_unverified: {signal.ticker} payload omits account_size_eur.")
        return

    implied_risk_eur = (Decimal(shares) * risk_per_share) / effective_fx
    risk_pct = (
        Decimal(str(risk_percentage))
        if (risk_percentage is not None and risk_percentage > 0)
        else DEFAULT_RISK_PCT
    )
    expected_budget_eur = min(broker_equity_eur * risk_pct, PHASE1_MAX_RISK_EUR)
    if expected_budget_eur <= 0:
        notes.append(f"sizing_basis_unverified: {signal.ticker} payload omits account_size_eur.")
        return

    rel_diff = abs(implied_risk_eur - expected_budget_eur) / expected_budget_eur
    if rel_diff > SIZING_MISMATCH_REL_THRESHOLD:
        notes.append(
            f"sizing_basis_mismatch_suspected: {signal.ticker} omits account_size_eur "
            f"(implied risk €{implied_risk_eur:.2f} vs expected budget €{expected_budget_eur:.2f})."
        )
        return
    notes.append(f"sizing_basis_unverified: {signal.ticker} payload omits account_size_eur.")
