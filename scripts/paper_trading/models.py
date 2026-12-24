"""Immutable domain models for Forseti-to-Alpaca paper trading orders."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
import os
from pathlib import Path
import re
from typing import Any, Literal

AccountMode = Literal["paper", "live"]
TimeInForce = Literal["gtc", "day"]
Decision = Literal["trade", "watchlist", "no_trade"]
ExecutionOutcome = Literal["dry_run", "submitted", "skipped", "rejected", "failed"]
CriticCohort = Literal["clean", "penalized", "unknown"]
SlotRankingMode = Literal[
    "risk_reward_x_confidence",
    "confidence_desc",
    "risk_reward_desc",
    "ticker_asc",
    "input_order",
    "cross_sectional_rs",
]
DrawdownThrottleMode = Literal["scale_risk", "halt"]

VALID_SLOT_RANKINGS: frozenset[str] = frozenset(
    {
        "risk_reward_x_confidence",
        "confidence_desc",
        "risk_reward_desc",
        "ticker_asc",
        "input_order",
        "cross_sectional_rs",
    }
)
VALID_DRAWDOWN_MODES: frozenset[str] = frozenset({"scale_risk", "halt"})
SOFT_CRITIC_PENALTY_MAX = Decimal("0.10")
SOFT_ACCEPT_VERDICTS: frozenset[str] = frozenset({"accept", "pass"})
HARD_BLOCK_VERDICTS: frozenset[str] = frozenset({"revise", "reject", "downgrade"})
HARD_BLOCK_REASON_CODES: frozenset[str] = frozenset(
    {
        "violated_hard_rule",
        "stale_or_incomplete_data",
        "analyst_contradiction",
        "guardrail_analyst_contradiction",
        "guardrail_capped_watchlist",
        "guardrail_forced_no_trade",
        "guardrail_rejected: risk_number_mismatch",
        "guardrail_rejected: decision_upgrade_attempt",
        "guardrail_rejected: memo_claim_mismatch",
        "critic_requested_revision",
        "critic_reject_forced_no_trade",
        "critic_reject_applied",
    }
)
HARD_BLOCK_OBJECTION_CATEGORIES: frozenset[str] = frozenset(
    {
        "violated_hard_rule",
        "stale_or_incomplete_data",
        "risk_number_mismatch",
    }
)
_DISABLED_ENV_TOKENS: frozenset[str] = frozenset({"", "none", "null", "off", "disabled"})
_TRUE_ENV_TOKENS: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_ENV_TOKENS: frozenset[str] = frozenset({"0", "false", "no", "off", "none", "null", "disabled"})

_URL_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>\\]+")
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_BEARER_TOKEN_RE = re.compile(r"(?i)(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._~+/=-]+\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]*)?")
_ALPACA_KEY_RE = re.compile(r"(?<![A-Za-z0-9])(?:PK|AK)[A-Z0-9]{16,}(?![A-Za-z0-9])")
_PROJECT_NUMBER_RE = re.compile(r"(projects/)\d+")
_LONG_NUMBER_RE = re.compile(r"(?<!\.)\b\d{9,}\b")

_FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "account_number",
        "api_key",
        "api_secret",
        "apca_api_key_id",
        "apca_api_secret_key",
        "authorization",
        "bearer_token",
        "id_token",
        "password",
        "database_url",
    }
)
_ALLOWLISTED_ID_KEYS = frozenset(
    {
        "client_order_id",
        "trace_id",
        "run_id",
        "order_id",
        "symbol_backtest_run_id",
        "portfolio_backtest_run_id",
        "broker_order_id",
        "strategy_config_hash",
        "agent_run_id",
    }
)


def redact_public_text(text: str) -> str:
    """Scrub URLs, emails, bearer/JWT tokens, Alpaca keys, project numbers, and long IDs."""
    scrubbed = _URL_RE.sub("[url]", text)
    scrubbed = _EMAIL_RE.sub("[email]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub("[token]", scrubbed)
    scrubbed = _JWT_RE.sub("[token]", scrubbed)
    scrubbed = _ALPACA_KEY_RE.sub("[secret]", scrubbed)
    scrubbed = _PROJECT_NUMBER_RE.sub(r"\1[project-number]", scrubbed)
    return _LONG_NUMBER_RE.sub("[id]", scrubbed)


def _scrub_payload_string(text: str, *, allow_long_number: bool) -> str:
    scrubbed = _URL_RE.sub("[url]", text)
    scrubbed = _EMAIL_RE.sub("[email]", scrubbed)
    scrubbed = _BEARER_TOKEN_RE.sub("[token]", scrubbed)
    scrubbed = _JWT_RE.sub("[token]", scrubbed)
    scrubbed = _ALPACA_KEY_RE.sub("[secret]", scrubbed)
    scrubbed = _PROJECT_NUMBER_RE.sub(r"\1[project-number]", scrubbed)
    if allow_long_number:
        return scrubbed
    return _LONG_NUMBER_RE.sub("[id]", scrubbed)


def sanitize_snapshot_payload(value: Any) -> Any:
    """Recursively strip forbidden keys and scrub URLs/secrets while keeping structural IDs."""
    if isinstance(value, str):
        return _scrub_payload_string(value, allow_long_number=False)
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        for raw_key, item in value.items():
            normalized_key = str(raw_key).strip().lower().replace("-", "_")
            if normalized_key in _FORBIDDEN_PAYLOAD_KEYS:
                continue
            if isinstance(item, str):
                sanitized[str(raw_key)] = _scrub_payload_string(
                    item,
                    allow_long_number=normalized_key in _ALLOWLISTED_ID_KEYS,
                )
            else:
                sanitized[str(raw_key)] = sanitize_snapshot_payload(item)
        return sanitized
    if isinstance(value, list):
        return [sanitize_snapshot_payload(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_snapshot_payload(item) for item in value]
    return value


def format_decimal(value: Decimal, *, max_decimals: int = 4) -> str:
    """Format a Decimal with bounded precision and no trailing fractional zeros."""
    if not value.is_finite():
        return str(value)
    quantized = value.quantize(Decimal(10) ** -max_decimals, rounding=ROUND_HALF_UP)
    text = f"{quantized:f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _format_optional_fixed_decimal(value: Decimal | None, *, decimals: int = 4) -> str | None:
    if value is None or not value.is_finite():
        return None
    return f"{value:.{decimals}f}"


def _has_hard_block_code(reason_codes: tuple[str, ...]) -> bool:
    for code in reason_codes:
        normalized = str(code).strip().lower()
        if normalized in HARD_BLOCK_REASON_CODES or normalized.startswith("guardrail_rejected:"):
            return True
    return False


def _has_hard_block_objection(objection_counts: Mapping[str, int]) -> bool:
    for category, count in objection_counts.items():
        normalized = str(category).strip().lower()
        if normalized not in HARD_BLOCK_OBJECTION_CATEGORIES:
            continue
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return True
    return False


@dataclass(frozen=True)
class CriticSummary:
    """Critic/Guardrail summary extracted from POST /analyze responses."""

    status: str | None = None
    verdict: str | None = None
    applied_confidence_penalty: Decimal = Decimal("0")
    decision_changed: bool = False
    proposed_decision: str | None = None
    reason_codes: tuple[str, ...] = ()
    objection_counts: Mapping[str, int] = field(default_factory=dict)

    @property
    def hard_safety_block(self) -> bool:
        """Return True for non-overridable safety violations that cannot be bypassed."""
        if not self.applied_confidence_penalty.is_finite() or self.applied_confidence_penalty < Decimal("0"):
            return True
        if self.decision_changed:
            return True
        normalized_verdict = (self.verdict or "").strip().lower()
        if normalized_verdict not in {"", "revise"} and normalized_verdict not in SOFT_ACCEPT_VERDICTS:
            return True
        normalized_proposed = (self.proposed_decision or "").strip().lower()
        if normalized_proposed not in {"", "trade", "watchlist"}:
            return True
        return _has_hard_block_code(self.reason_codes) or _has_hard_block_objection(self.objection_counts)

    @property
    def blocks_auto_execute(self) -> bool:
        """Return True when Critic rejected, revised, downgraded, or applied a high-severity penalty."""
        if self.hard_safety_block:
            return True
        normalized_verdict = (self.verdict or "").strip().lower()
        if normalized_verdict != "" and normalized_verdict not in SOFT_ACCEPT_VERDICTS:
            return True
        if self.proposed_decision is not None and self.proposed_decision.strip().lower() != "trade":
            return True
        if self.applied_confidence_penalty > SOFT_CRITIC_PENALTY_MAX:
            return True
        if self.applied_confidence_penalty > Decimal("0") and normalized_verdict not in SOFT_ACCEPT_VERDICTS:
            return True
        return False

    @property
    def is_soft_penalty(self) -> bool:
        """Return True when Critic applied a soft penalty without blocking auto-execution."""
        if self.blocks_auto_execute:
            return False
        normalized_verdict = (self.verdict or "").strip().lower()
        return (
            self.applied_confidence_penalty > Decimal("0")
            and normalized_verdict in SOFT_ACCEPT_VERDICTS
        )

    def describe(self) -> str:
        parts: list[str] = []
        if self.verdict:
            parts.append(f"verdict={self.verdict}")
        if not self.applied_confidence_penalty.is_finite():
            parts.append(f"penalty={self.applied_confidence_penalty}")
        elif self.applied_confidence_penalty > 0:
            parts.append(f"penalty=-{format_decimal(self.applied_confidence_penalty)}")
        elif self.applied_confidence_penalty < 0:
            parts.append(f"penalty={format_decimal(self.applied_confidence_penalty)}")
        if self.proposed_decision and self.proposed_decision != "trade":
            parts.append(f"proposed={self.proposed_decision}")
        if self.status and self.status != "completed":
            parts.append(f"status={self.status}")
        return ", ".join(parts) if parts else "clean"

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verdict": self.verdict,
            "applied_confidence_penalty": (
                f"{self.applied_confidence_penalty:.4f}"
                if self.applied_confidence_penalty.is_finite()
                else str(self.applied_confidence_penalty)
            ),
            "decision_changed": self.decision_changed,
            "proposed_decision": self.proposed_decision,
            "reason_codes": list(self.reason_codes),
            "objection_counts": dict(self.objection_counts),
            "blocks_auto_execute": self.blocks_auto_execute,
            "is_soft_penalty": self.is_soft_penalty,
        }


def derive_critic_cohort(critic_effect: CriticSummary | None) -> CriticCohort:
    """Derive a coarse Critic cohort label from a CriticSummary."""
    if critic_effect is None:
        return "unknown"
    if critic_effect.blocks_auto_execute:
        return "penalized"
    return "clean"


DEFAULT_MAX_ANALYZE_CANDIDATES = 12


@dataclass(frozen=True)
class PortfolioRiskConfig:
    """Deterministic portfolio-level heat, sector, position, ranking, and drawdown rules."""

    max_portfolio_heat_pct: Decimal | None = Decimal("0.06")
    max_positions_per_sector: int | None = 2
    max_sector_heat_pct: Decimal | None = None
    max_open_positions: int | None = 6
    slot_ranking: SlotRankingMode = "risk_reward_x_confidence"
    drawdown_throttle_pct: Decimal | None = Decimal("0.05")
    drawdown_throttle_usd: Decimal | None = None
    drawdown_throttle_mode: DrawdownThrottleMode = "scale_risk"
    drawdown_risk_multiplier: Decimal = Decimal("0.5")
    unbracketed_stop_fallback_pct: Decimal = Decimal("0.15")
    phase1_drawdown_cap_eur: Decimal = Decimal("1000.00")
    peak_equity_override_usd: Decimal | None = None
    hwm_state_path: Path | None = None
    enable_312_ranking: bool = False
    enable_312_haircut: bool = False
    max_analyze_candidates: int | None = DEFAULT_MAX_ANALYZE_CANDIDATES

    def __post_init__(self) -> None:
        _validate_portfolio_risk_config(self)

    @property
    def uses_312_ranking(self) -> bool:
        """Return True when #312 cross-sectional RS ranking is enabled."""
        return self.enable_312_ranking or self.slot_ranking == "cross_sectional_rs"

    @property
    def has_active_governance(self) -> bool:
        """Return True when any portfolio cap, ranking, drawdown throttle, or HWM tracking is active."""
        return any(
            (
                self.max_portfolio_heat_pct is not None,
                self.max_positions_per_sector is not None,
                self.max_sector_heat_pct is not None,
                self.max_open_positions is not None,
                self.slot_ranking != "input_order",
                self.drawdown_throttle_pct is not None,
                self.drawdown_throttle_usd is not None,
                self.peak_equity_override_usd is not None,
                self.hwm_state_path is not None,
            )
        )

    @classmethod
    def uncapped(cls) -> PortfolioRiskConfig:
        """Return a permissive config preserving legacy input-order uncapped execution."""
        return cls(
            max_portfolio_heat_pct=None,
            max_positions_per_sector=None,
            max_sector_heat_pct=None,
            max_open_positions=None,
            slot_ranking="input_order",
            drawdown_throttle_pct=None,
            drawdown_throttle_usd=None,
            drawdown_throttle_mode="halt",
            drawdown_risk_multiplier=Decimal("0.5"),
            unbracketed_stop_fallback_pct=Decimal("0.15"),
            phase1_drawdown_cap_eur=Decimal("1000.00"),
            peak_equity_override_usd=None,
            hwm_state_path=None,
            enable_312_ranking=False,
            enable_312_haircut=False,
            max_analyze_candidates=None,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> PortfolioRiskConfig:
        """Build PortfolioRiskConfig from PAPER_* environment variables with safe defaults."""
        source = os.environ if env is None else env
        return cls(
            max_portfolio_heat_pct=_env_optional_decimal(
                source, "PAPER_MAX_PORTFOLIO_HEAT_PCT", default=Decimal("0.06")
            ),
            max_positions_per_sector=_env_optional_int(
                source, "PAPER_MAX_POSITIONS_PER_SECTOR", default=2
            ),
            max_sector_heat_pct=_env_optional_decimal(
                source, "PAPER_MAX_SECTOR_HEAT_PCT", default=None
            ),
            max_open_positions=_env_optional_int(
                source, "PAPER_MAX_OPEN_POSITIONS", default=6
            ),
            slot_ranking=_env_slot_ranking(source),
            drawdown_throttle_pct=_env_optional_decimal(
                source, "PAPER_DRAWDOWN_THROTTLE_PCT", default=Decimal("0.05")
            ),
            drawdown_throttle_usd=_env_optional_decimal(
                source, "PAPER_DRAWDOWN_THROTTLE_USD", default=None
            ),
            drawdown_throttle_mode=_env_drawdown_mode(source),
            drawdown_risk_multiplier=_env_required_decimal(
                source, "PAPER_DRAWDOWN_RISK_MULTIPLIER", default=Decimal("0.5")
            ),
            unbracketed_stop_fallback_pct=_env_required_decimal(
                source, "PAPER_UNBRACKETED_STOP_FALLBACK_PCT", default=Decimal("0.15")
            ),
            phase1_drawdown_cap_eur=_env_required_decimal(
                source, "PAPER_PHASE1_DRAWDOWN_CAP_EUR", default=Decimal("1000.00")
            ),
            peak_equity_override_usd=_env_optional_decimal(
                source, "PAPER_EQUITY_HWM_USD", default=None
            ),
            hwm_state_path=_env_optional_path(source, "PAPER_EQUITY_HWM_FILE"),
            enable_312_ranking=_env_bool(source, "PAPER_ENABLE_312_RANKING", default=False),
            enable_312_haircut=_env_bool(source, "PAPER_ENABLE_312_HAIRCUT", default=False),
            max_analyze_candidates=_env_optional_int(
                source,
                "PAPER_MAX_ANALYZE_CANDIDATES",
                default=DEFAULT_MAX_ANALYZE_CANDIDATES,
            ),
        )


def _validate_portfolio_risk_config(config: PortfolioRiskConfig) -> None:
    _validate_optional_unit_decimal(config.max_portfolio_heat_pct, "max_portfolio_heat_pct", inclusive_one=True)
    _validate_optional_unit_decimal(config.max_sector_heat_pct, "max_sector_heat_pct", inclusive_one=True)
    _validate_optional_unit_decimal(config.drawdown_throttle_pct, "drawdown_throttle_pct", inclusive_one=False)
    _validate_optional_unit_decimal(config.drawdown_risk_multiplier, "drawdown_risk_multiplier", inclusive_one=True)
    _validate_optional_unit_decimal(
        config.unbracketed_stop_fallback_pct, "unbracketed_stop_fallback_pct", inclusive_one=True
    )
    _validate_optional_positive_int(config.max_positions_per_sector, "max_positions_per_sector")
    _validate_optional_positive_int(config.max_open_positions, "max_open_positions")
    _validate_optional_positive_int(config.max_analyze_candidates, "max_analyze_candidates")
    _validate_optional_positive_decimal(config.drawdown_throttle_usd, "drawdown_throttle_usd")
    _validate_optional_positive_decimal(config.phase1_drawdown_cap_eur, "phase1_drawdown_cap_eur")
    _validate_optional_positive_decimal(config.peak_equity_override_usd, "peak_equity_override_usd")
    if config.slot_ranking not in VALID_SLOT_RANKINGS:
        raise ValueError(f"Unsupported slot_ranking: {config.slot_ranking!r}")
    if config.drawdown_throttle_mode not in VALID_DRAWDOWN_MODES:
        raise ValueError(f"Unsupported drawdown_throttle_mode: {config.drawdown_throttle_mode!r}")


def _validate_optional_unit_decimal(value: Decimal | None, name: str, *, inclusive_one: bool) -> None:
    if value is None:
        return
    upper_ok = value <= Decimal("1") if inclusive_one else value < Decimal("1")
    if not value.is_finite() or value <= Decimal("0") or not upper_ok:
        bound = "(0, 1]" if inclusive_one else "(0, 1)"
        raise ValueError(f"{name} must be within {bound}; got {value!r}.")


def _validate_optional_positive_int(value: int | None, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be >= 1; got {value!r}.")


def _validate_optional_positive_decimal(value: Decimal | None, name: str) -> None:
    if value is None:
        return
    if not value.is_finite() or value <= Decimal("0"):
        raise ValueError(f"{name} must be > 0; got {value!r}.")


def _parse_decimal_str(raw: str, name: str) -> Decimal:
    try:
        parsed = Decimal(raw)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid decimal for {name}: {raw!r}") from exc
    if not parsed.is_finite():
        raise ValueError(f"{name} must be finite; got {raw!r}")
    return parsed


def _env_optional_decimal(env: Mapping[str, str], name: str, *, default: Decimal | None) -> Decimal | None:
    raw = env.get(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_ENV_TOKENS:
        return None
    return _parse_decimal_str(cleaned, name)


def _env_required_decimal(env: Mapping[str, str], name: str, *, default: Decimal) -> Decimal:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    return _parse_decimal_str(raw.strip(), name)


def _env_optional_int(env: Mapping[str, str], name: str, *, default: int | None) -> int | None:
    raw = env.get(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_ENV_TOKENS:
        return None
    try:
        return int(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid integer for {name}: {cleaned!r}") from exc


def _env_optional_path(env: Mapping[str, str], name: str) -> Path | None:
    raw = env.get(name)
    if raw is None:
        return None
    cleaned = raw.strip()
    if cleaned.lower() in _DISABLED_ENV_TOKENS:
        return None
    return Path(cleaned)


def _env_bool(env: Mapping[str, str], name: str, *, default: bool) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if not cleaned:
        return default
    if cleaned in _TRUE_ENV_TOKENS:
        return True
    if cleaned in _FALSE_ENV_TOKENS:
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _env_slot_ranking(env: Mapping[str, str]) -> SlotRankingMode:
    raw = env.get("PAPER_SLOT_RANKING")
    if raw is None or not raw.strip():
        return "risk_reward_x_confidence"
    cleaned = raw.strip()
    if cleaned == "risk_reward_x_confidence":
        return "risk_reward_x_confidence"
    if cleaned == "confidence_desc":
        return "confidence_desc"
    if cleaned == "risk_reward_desc":
        return "risk_reward_desc"
    if cleaned == "ticker_asc":
        return "ticker_asc"
    if cleaned == "input_order":
        return "input_order"
    if cleaned == "cross_sectional_rs":
        return "cross_sectional_rs"
    raise ValueError(f"Unsupported PAPER_SLOT_RANKING: {cleaned!r}")


def _env_drawdown_mode(env: Mapping[str, str]) -> DrawdownThrottleMode:
    raw = env.get("PAPER_DRAWDOWN_THROTTLE_MODE")
    if raw is None or not raw.strip():
        return "scale_risk"
    cleaned = raw.strip()
    if cleaned == "scale_risk":
        return "scale_risk"
    if cleaned == "halt":
        return "halt"
    raise ValueError(f"Unsupported PAPER_DRAWDOWN_THROTTLE_MODE: {cleaned!r}")


@dataclass(frozen=True)
class TradeSignal:
    """Normalized recommendation extracted from Forseti POST /analyze or GET /screening."""

    ticker: str
    decision: Decision | None
    status: Literal["ok", "error"] = "ok"
    entry_range: tuple[Decimal, Decimal] | None = None
    stop_loss: Decimal | None = None
    take_profit: tuple[Decimal, Decimal] | None = None
    risk_reward: Decimal | None = None
    position_size_eur: Decimal | None = None
    confidence: Decimal | None = None
    time_stop_at: date | None = None
    trace_id: str | None = None
    generated_at: str | None = None
    warnings: tuple[str, ...] = ()
    error: str | None = None
    sector_tag: str | None = None
    checklist_score: int | None = None
    debug_reason: str | None = None
    critic_effect: CriticSummary | None = None
    fundamental_signal: str | None = None
    technical_signal: str | None = None
    synthesizer_fallback: bool | None = None
    synthesizer_decision_changed: bool | None = None
    synthesizer_proposed_decision: str | None = None
    estimated_cost_usd: Decimal | None = None
    ranking_score: Decimal | None = None
    shares: int | None = None
    position_size_usd: Decimal | None = None
    fx_usd_per_eur: Decimal | None = None
    account_size_eur: Decimal | None = None


@dataclass(frozen=True)
class BracketOrderPlan:
    """Validated long bracket limit buy order ready for Alpaca Paper Trading API v2."""

    symbol: str
    qty: int
    limit_price: Decimal
    stop_loss_price: Decimal
    take_profit_price: Decimal
    time_in_force: TimeInForce
    client_order_id: str
    entry_range: tuple[Decimal, Decimal]
    take_profit_2: Decimal | None = None
    position_size_eur: Decimal | None = None
    time_stop_at: date | None = None
    trace_id: str | None = None
    warnings: tuple[str, ...] = ()
    critic_cohort: CriticCohort = "unknown"
    critic_verdict: str | None = None
    critic_penalty: Decimal | None = None
    critic_haircut_multiplier: Decimal = Decimal("1.0000")

    @property
    def estimated_notional_usd(self) -> Decimal:
        return (self.limit_price * Decimal(self.qty)).quantize(Decimal("0.01"))

    def to_alpaca_payload(self) -> dict[str, Any]:
        """Serialize to Alpaca REST API v2 POST /v2/orders bracket payload."""
        return {
            "symbol": self.symbol,
            "qty": str(self.qty),
            "side": "buy",
            "type": "limit",
            "limit_price": f"{self.limit_price:.2f}",
            "time_in_force": self.time_in_force,
            "order_class": "bracket",
            "client_order_id": self.client_order_id,
            "take_profit": {"limit_price": f"{self.take_profit_price:.2f}"},
            "stop_loss": {"stop_price": f"{self.stop_loss_price:.2f}"},
        }

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "limit_price": f"{self.limit_price:.2f}",
            "stop_loss_price": f"{self.stop_loss_price:.2f}",
            "take_profit_price": f"{self.take_profit_price:.2f}",
            "take_profit_2": f"{self.take_profit_2:.2f}" if self.take_profit_2 is not None else None,
            "time_in_force": self.time_in_force,
            "estimated_notional_usd": f"{self.estimated_notional_usd:.2f}",
            "client_order_id": self.client_order_id,
            "time_stop_at": self.time_stop_at.isoformat() if self.time_stop_at is not None else None,
            "trace_id": self.trace_id,
            "warnings": list(self.warnings),
            "critic_cohort": self.critic_cohort,
            "critic_verdict": self.critic_verdict,
            "critic_penalty": _format_optional_fixed_decimal(self.critic_penalty, decimals=4),
            "critic_haircut_multiplier": (
                f"{self.critic_haircut_multiplier:.4f}"
                if self.critic_haircut_multiplier.is_finite()
                else "1.0000"
            ),
            "alpaca_payload": self.to_alpaca_payload(),
        }


@dataclass(frozen=True)
class SkippedSignal:
    """A Forseti signal that will not produce an order, with explicit machine-readable reason."""

    ticker: str
    reason: str
    detail: str
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "reason": self.reason,
            "detail": self.detail,
            "is_error": self.is_error,
        }


@dataclass(frozen=True)
class PaperAccount:
    """Snapshot of the Alpaca Paper Trading account."""

    account_number: str
    status: str
    currency: str
    buying_power: Decimal
    cash: Decimal
    equity: Decimal
    portfolio_value: Decimal
    trading_blocked: bool
    account_blocked: bool
    last_equity: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "account_number": self.account_number,
            "status": self.status,
            "currency": self.currency,
            "buying_power": f"{self.buying_power:.2f}",
            "cash": f"{self.cash:.2f}",
            "equity": f"{self.equity:.2f}",
            "portfolio_value": f"{self.portfolio_value:.2f}",
            "last_equity": f"{self.last_equity:.2f}" if self.last_equity is not None else None,
            "trading_blocked": self.trading_blocked,
            "account_blocked": self.account_blocked,
        }


@dataclass(frozen=True)
class PaperPosition:
    """Open position in the Alpaca Paper Trading account."""

    symbol: str
    qty: Decimal
    side: str
    avg_entry_price: Decimal
    current_price: Decimal
    market_value: Decimal
    unrealized_pl: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "qty": str(self.qty),
            "side": self.side,
            "avg_entry_price": f"{self.avg_entry_price:.2f}",
            "current_price": f"{self.current_price:.2f}",
            "market_value": f"{self.market_value:.2f}",
            "unrealized_pl": f"{self.unrealized_pl:.2f}",
        }


@dataclass(frozen=True)
class PaperOrderLeg:
    """Nested leg (e.g., protective stop or take-profit) inside an Alpaca open order."""

    order_id: str
    symbol: str
    side: str
    order_type: str
    qty: str
    status: str
    filled_qty: str = "0"
    limit_price: str | None = None
    stop_price: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side,
            "type": self.order_type,
            "qty": self.qty,
            "filled_qty": self.filled_qty,
            "status": self.status,
            "limit_price": self.limit_price,
            "stop_price": self.stop_price,
        }


@dataclass(frozen=True)
class PaperOrder:
    """Order in the Alpaca Paper Trading account (open or closed, optionally with OCO legs)."""

    order_id: str
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    qty: str
    status: str
    time_in_force: str
    limit_price: str | None = None
    stop_price: str | None = None
    created_at: datetime | None = None
    filled_at: datetime | None = None
    canceled_at: datetime | None = None
    expired_at: datetime | None = None
    filled_qty: Decimal | None = None
    filled_avg_price: Decimal | None = None
    order_class: str | None = None
    legs: tuple[PaperOrder, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "side": self.side,
            "type": self.order_type,
            "qty": self.qty,
            "order_class": self.order_class,
            "status": self.status,
            "time_in_force": self.time_in_force,
            "limit_price": self.limit_price,
            "stop_price": self.stop_price,
            "created_at": self.created_at.isoformat() if self.created_at is not None else None,
            "filled_at": self.filled_at.isoformat() if self.filled_at is not None else None,
            "canceled_at": self.canceled_at.isoformat() if self.canceled_at is not None else None,
            "expired_at": self.expired_at.isoformat() if self.expired_at is not None else None,
            "filled_qty": str(self.filled_qty) if self.filled_qty is not None else None,
            "filled_avg_price": str(self.filled_avg_price) if self.filled_avg_price is not None else None,
            "legs": [leg.to_dict() for leg in self.legs],
        }


@dataclass(frozen=True)
class SectorRiskSummary:
    """Redacted per-sector position, order, slot, and heat exposure summary."""

    sector_tag: str
    open_positions: int
    open_entry_orders: int
    active_slots: int
    heat_usd: Decimal
    heat_pct: Decimal

    def to_dict(self) -> dict[str, Any]:
        return {
            "sector_tag": self.sector_tag,
            "open_positions": self.open_positions,
            "open_entry_orders": self.open_entry_orders,
            "active_slots": self.active_slots,
            "heat_usd": f"{self.heat_usd:.2f}",
            "heat_pct": format_decimal(self.heat_pct, max_decimals=6),
        }


@dataclass(frozen=True)
class PortfolioRiskSnapshot:
    """Redacted live broker-backed portfolio heat, sector, and drawdown snapshot."""

    equity_usd: Decimal
    peak_equity_usd: Decimal
    drawdown_usd: Decimal
    drawdown_pct: Decimal
    drawdown_throttle_active: bool
    drawdown_throttle_mode: str
    phase1_drawdown_cap_eur: Decimal
    exceeds_phase1_cap: bool
    open_positions_count: int
    open_entry_orders_count: int
    active_slots_count: int
    open_positions_heat_usd: Decimal
    open_orders_heat_usd: Decimal
    total_heat_usd: Decimal
    total_heat_pct: Decimal
    unbracketed_positions: tuple[str, ...] = ()
    unbracketed_orders: tuple[str, ...] = ()
    by_sector: dict[str, SectorRiskSummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "equity_usd": f"{self.equity_usd:.2f}",
            "peak_equity_usd": f"{self.peak_equity_usd:.2f}",
            "drawdown_usd": f"{self.drawdown_usd:.2f}",
            "drawdown_pct": format_decimal(self.drawdown_pct, max_decimals=6),
            "drawdown_throttle_active": self.drawdown_throttle_active,
            "drawdown_throttle_mode": self.drawdown_throttle_mode,
            "phase1_drawdown_cap_eur": f"{self.phase1_drawdown_cap_eur:.2f}",
            "exceeds_phase1_cap": self.exceeds_phase1_cap,
            "open_positions_count": self.open_positions_count,
            "open_entry_orders_count": self.open_entry_orders_count,
            "active_slots_count": self.active_slots_count,
            "open_positions_heat_usd": f"{self.open_positions_heat_usd:.2f}",
            "open_orders_heat_usd": f"{self.open_orders_heat_usd:.2f}",
            "total_heat_usd": f"{self.total_heat_usd:.2f}",
            "total_heat_pct": format_decimal(self.total_heat_pct, max_decimals=6),
            "unbracketed_positions": list(self.unbracketed_positions),
            "unbracketed_orders": list(self.unbracketed_orders),
            "by_sector": {sector: summary.to_dict() for sector, summary in sorted(self.by_sector.items())},
        }


@dataclass(frozen=True)
class AccountFillActivity:
    """Executed trade fill activity from Alpaca GET /v2/account/activities/FILL."""

    activity_id: str
    symbol: str
    side: str
    qty: Decimal
    price: Decimal
    transaction_time: datetime | None
    order_id: str
    order_status: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "activity_id": self.activity_id,
            "symbol": self.symbol,
            "side": self.side,
            "qty": str(self.qty),
            "price": f"{self.price:.4f}",
            "transaction_time": self.transaction_time.isoformat() if self.transaction_time is not None else None,
            "order_id": self.order_id,
            "order_status": self.order_status,
        }


@dataclass(frozen=True)
class MacroSnapshot:
    """Latest macro observation returned by Forseti GET /macro/latest."""

    obs_date: date | None
    vix: Decimal | None
    eur_usd: Decimal | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_date": self.obs_date.isoformat() if self.obs_date is not None else None,
            "vix": format_decimal(self.vix) if self.vix is not None else None,
            "eur_usd": format_decimal(self.eur_usd) if self.eur_usd is not None else None,
        }


@dataclass(frozen=True)
class LifecycleAction:
    """Single lifecycle reconciliation decision, broker action, or error."""

    symbol: str
    action: str
    detail: str
    order_id: str | None = None
    client_order_id: str | None = None
    is_error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "action": self.action,
            "detail": self.detail,
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "is_error": self.is_error,
        }


@dataclass(frozen=True)
class LifecycleReport:
    """Result of broker lifecycle reconciliation across open orders and positions."""

    mode: Literal["dry_run", "execute"]
    trading_date_et: str
    actions: tuple[LifecycleAction, ...] = ()
    notes: tuple[str, ...] = ()
    refreshed_positions: tuple[PaperPosition, ...] = ()
    refreshed_orders: tuple[PaperOrder, ...] = ()
    closed_orders_truncated: bool = False

    @property
    def has_failures(self) -> bool:
        return any(action.is_error for action in self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "trading_date_et": self.trading_date_et,
            "has_failures": self.has_failures,
            "closed_orders_truncated": self.closed_orders_truncated,
            "actions": [action.to_dict() for action in self.actions],
            "notes": list(self.notes),
            "refreshed_positions": [position.to_dict() for position in self.refreshed_positions],
            "refreshed_orders": [order.to_dict() for order in self.refreshed_orders],
        }


@dataclass(frozen=True)
class SubmittedOrder:
    """Confirmation returned by Alpaca Paper Trading POST /v2/orders."""

    order_id: str
    client_order_id: str
    symbol: str
    status: str
    qty: str
    limit_price: str | None = None
    leg_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "client_order_id": self.client_order_id,
            "symbol": self.symbol,
            "status": self.status,
            "qty": self.qty,
            "limit_price": self.limit_price,
            "leg_count": self.leg_count,
        }


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _parse_optional_decimal_text(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return parsed if parsed.is_finite() else None


def _format_win_rate(value: Any) -> str:
    parsed = _parse_optional_decimal_text(value)
    if parsed is None:
        return "n/a"
    pct = parsed * Decimal("100") if parsed <= Decimal("1") else parsed
    return f"{pct.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


def _format_eur(
    value: Any,
    *,
    default_value: Decimal | None = None,
    trim_whole: bool = False,
) -> str:
    parsed = _parse_optional_decimal_text(value)
    if parsed is None:
        parsed = default_value
    if parsed is None:
        return "n/a"
    if trim_whole and parsed == parsed.to_integral_value():
        return f"€{int(parsed):,}"
    return f"€{parsed.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


def format_backtest_metrics_brief(summary: Mapping[str, Any]) -> str:
    """Render a compact single-line summary of key backtest metrics without '|' characters."""
    if not summary:
        return "n/a"
    total_trades = summary.get("total_trades", 0)
    win_rate = _format_win_rate(summary.get("win_rate"))
    net_ret = _parse_optional_decimal_text(summary.get("net_return_after_costs_pct"))
    net_str = f"{net_ret.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)}%" if net_ret is not None else "n/a"
    max_dd = _format_eur(summary.get("max_drawdown_eur"))
    cap = _format_eur(summary.get("phase1_drawdown_cap_eur"), default_value=Decimal("1000"), trim_whole=True)
    exceeded = bool(summary.get("exceeded_drawdown_cap", False))
    cap_status = "EXCEEDED" if exceeded else "ok"
    return (
        f"{total_trades} trades, win_rate={win_rate}, "
        f"net_return={net_str}, max_dd={max_dd} vs {cap} cap ({cap_status})"
    )


@dataclass(frozen=True)
class TradeBacktestSnapshotSummary:
    """Persisted symbol + portfolio backtest snapshot attached to a submitted order."""

    client_order_id: str
    account_mode: AccountMode
    ticker: str
    symbol_backtest_run_id: str | None = None
    portfolio_backtest_run_id: str | None = None
    as_of_date: str | None = None
    engine_version: str | None = None
    strategy_config_hash: str | None = None
    survivorship_caveat: str | None = None
    symbol_summary: dict[str, Any] = field(default_factory=dict)
    portfolio_summary: dict[str, Any] = field(default_factory=dict)
    snapshot_id: int | None = None
    critic_verdict: str | None = None
    critic_penalty: Decimal | None = None
    critic_haircut_multiplier: Decimal | None = None

    @classmethod
    def from_api_response(
        cls,
        payload: Mapping[str, Any],
        *,
        fallback_client_order_id: str,
        fallback_account_mode: AccountMode,
        fallback_ticker: str,
    ) -> TradeBacktestSnapshotSummary:
        raw_mode = payload.get("account_mode")
        resolved_mode: AccountMode = "live" if raw_mode == "live" else (
            "paper" if raw_mode == "paper" else fallback_account_mode
        )
        raw_symbol = payload.get("symbol_summary")
        raw_portfolio = payload.get("portfolio_summary")
        raw_id = payload.get("id")
        return cls(
            snapshot_id=raw_id if isinstance(raw_id, int) and not isinstance(raw_id, bool) else None,
            client_order_id=_optional_text(payload.get("client_order_id")) or fallback_client_order_id,
            account_mode=resolved_mode,
            ticker=(_optional_text(payload.get("ticker")) or fallback_ticker).upper(),
            symbol_backtest_run_id=_optional_text(payload.get("symbol_backtest_run_id")),
            portfolio_backtest_run_id=_optional_text(payload.get("portfolio_backtest_run_id")),
            as_of_date=_optional_text(payload.get("as_of_date")),
            engine_version=_optional_text(payload.get("engine_version")),
            strategy_config_hash=_optional_text(payload.get("strategy_config_hash")),
            survivorship_caveat=_optional_text(payload.get("survivorship_caveat")),
            symbol_summary=dict(raw_symbol) if isinstance(raw_symbol, Mapping) else {},
            portfolio_summary=dict(raw_portfolio) if isinstance(raw_portfolio, Mapping) else {},
            critic_verdict=_optional_text(payload.get("critic_verdict")),
            critic_penalty=_parse_optional_decimal_text(payload.get("critic_penalty")),
            critic_haircut_multiplier=_parse_optional_decimal_text(payload.get("critic_haircut_multiplier")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.snapshot_id,
            "client_order_id": self.client_order_id,
            "account_mode": self.account_mode,
            "ticker": self.ticker,
            "symbol_backtest_run_id": self.symbol_backtest_run_id,
            "portfolio_backtest_run_id": self.portfolio_backtest_run_id,
            "as_of_date": self.as_of_date,
            "engine_version": self.engine_version,
            "strategy_config_hash": self.strategy_config_hash,
            "survivorship_caveat": self.survivorship_caveat,
            "symbol_summary": dict(self.symbol_summary),
            "portfolio_summary": dict(self.portfolio_summary),
            "critic_verdict": self.critic_verdict,
            "critic_penalty": _format_optional_fixed_decimal(self.critic_penalty, decimals=4),
            "critic_haircut_multiplier": _format_optional_fixed_decimal(self.critic_haircut_multiplier, decimals=4),
        }


@dataclass(frozen=True)
class ExecutionItemResult:
    """Per-ticker result recorded in the final execution report."""

    ticker: str
    outcome: ExecutionOutcome
    reason: str
    detail: str
    plan: BracketOrderPlan | None = None
    submitted_order: SubmittedOrder | None = None
    backtest_snapshot: TradeBacktestSnapshotSummary | None = None
    backtest_warning: str | None = None
    pending_snapshot_path: str | None = None
    drawdown_throttle_applied: bool = False
    ranking_score: Decimal | None = None
    incremental_heat_usd: Decimal | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "outcome": self.outcome,
            "reason": self.reason,
            "detail": self.detail,
            "plan": self.plan.to_summary_dict() if self.plan is not None else None,
            "submitted_order": self.submitted_order.to_dict() if self.submitted_order is not None else None,
            "backtest_snapshot": self.backtest_snapshot.to_dict() if self.backtest_snapshot is not None else None,
            "backtest_warning": self.backtest_warning,
            "pending_snapshot_path": self.pending_snapshot_path,
            "drawdown_throttle_applied": self.drawdown_throttle_applied,
            "ranking_score": format_decimal(self.ranking_score) if self.ranking_score is not None else None,
            "incremental_heat_usd": f"{self.incremental_heat_usd:.2f}" if self.incremental_heat_usd is not None else None,
        }


@dataclass(frozen=True)
class ExecutionReport:
    """Full run output across all evaluated Forseti signals."""

    mode: Literal["dry_run", "execute"]
    broker_checked: bool
    results: tuple[ExecutionItemResult, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    portfolio_risk_before: PortfolioRiskSnapshot | None = None
    portfolio_risk_after: PortfolioRiskSnapshot | None = None
    lifecycle_actions: tuple[LifecycleAction, ...] = ()

    @property
    def has_failures(self) -> bool:
        return any(item.outcome == "failed" for item in self.results) or any(
            action.is_error for action in self.lifecycle_actions
        )

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, int] = {
            "total": len(self.results),
            "dry_run": 0,
            "submitted": 0,
            "skipped": 0,
            "rejected": 0,
            "failed": 0,
        }
        for item in self.results:
            counts[item.outcome] += 1
        return {
            "mode": self.mode,
            "broker_checked": self.broker_checked,
            "summary": counts,
            "portfolio_risk_before": (
                self.portfolio_risk_before.to_dict() if self.portfolio_risk_before is not None else None
            ),
            "portfolio_risk_after": (
                self.portfolio_risk_after.to_dict() if self.portfolio_risk_after is not None else None
            ),
            "lifecycle_actions": [action.to_dict() for action in self.lifecycle_actions],
            "notes": list(self.notes),
            "results": [item.to_dict() for item in self.results],
        }


@dataclass(frozen=True)
class WatchlistRunnerUp:
    """High-scoring watchlist ticker downgraded during screening (e.g. R:R below minimum)."""

    ticker: str
    sector_tag: str | None = None
    checklist_score: int | None = None
    debug_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "sector_tag": self.sector_tag,
            "checklist_score": self.checklist_score,
            "debug_reason": self.debug_reason,
        }


@dataclass(frozen=True)
class ScreeningSummary:
    """Summary of Stage 1 deterministic GET /screening results."""

    generated_at: str | None
    engine_version: str | None
    total: int
    trade_count: int
    watchlist_count: int
    no_trade_count: int
    error_count: int
    trade_candidates: tuple[str, ...] = ()
    watchlist_runners_up: tuple[WatchlistRunnerUp, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "engine_version": self.engine_version,
            "total": self.total,
            "trade": self.trade_count,
            "watchlist": self.watchlist_count,
            "no_trade": self.no_trade_count,
            "errors": self.error_count,
            "trade_candidates": list(self.trade_candidates),
            "watchlist_runners_up": [item.to_dict() for item in self.watchlist_runners_up],
        }


@dataclass(frozen=True)
class AccountSnapshot:
    """Redacted Alpaca Paper account snapshot (deliberately omits account_number)."""

    status: str
    currency: str
    equity: Decimal
    cash: Decimal
    buying_power: Decimal
    positions: tuple[PaperPosition, ...] = ()
    open_orders: tuple[PaperOrder, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "currency": self.currency,
            "equity": f"{self.equity:.2f}",
            "cash": f"{self.cash:.2f}",
            "buying_power": f"{self.buying_power:.2f}",
            "positions": [position.to_dict() for position in self.positions],
            "open_orders": [order.to_dict() for order in self.open_orders],
        }


@dataclass(frozen=True)
class AutoRunReport:
    """End-to-end report for the automated screening -> analyze -> paper-trade loop."""

    ran_at: str
    mode: Literal["dry_run", "execute"]
    require_clean_critic: bool
    trading_day_skipped: bool = False
    trading_date_et: str | None = None
    skip_reason: str | None = None
    screening: ScreeningSummary | None = None
    analyzed_signals: tuple[TradeSignal, ...] = ()
    execution_report: ExecutionReport | None = None
    account_after: AccountSnapshot | None = None
    notes: tuple[str, ...] = ()
    portfolio_risk_before: PortfolioRiskSnapshot | None = None
    portfolio_risk_after: PortfolioRiskSnapshot | None = None
    max_analyze_candidates: int | None = None
    stage2_analyzed_count: int = 0
    stage2_skipped_pre_analyze_count: int = 0
    pre_analyze_skips: tuple[SkippedSignal, ...] = ()

    @property
    def has_failures(self) -> bool:
        if self.execution_report is not None and self.execution_report.has_failures:
            return True
        return any(signal.status == "error" for signal in self.analyzed_signals)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran_at": self.ran_at,
            "mode": self.mode,
            "require_clean_critic": self.require_clean_critic,
            "trading_day_skipped": self.trading_day_skipped,
            "trading_date_et": self.trading_date_et,
            "skip_reason": self.skip_reason,
            "max_analyze_candidates": self.max_analyze_candidates,
            "stage2_analyzed_count": self.stage2_analyzed_count,
            "stage2_skipped_pre_analyze_count": self.stage2_skipped_pre_analyze_count,
            "pre_analyze_skips": [item.to_dict() for item in self.pre_analyze_skips],
            "screening": self.screening.to_dict() if self.screening is not None else None,
            "analyzed": [_signal_to_dict(signal) for signal in self.analyzed_signals],
            "execution": self.execution_report.to_dict() if self.execution_report is not None else None,
            "portfolio_risk_before": (
                self.portfolio_risk_before.to_dict() if self.portfolio_risk_before is not None else None
            ),
            "portfolio_risk_after": (
                self.portfolio_risk_after.to_dict() if self.portfolio_risk_after is not None else None
            ),
            "account_after": self.account_after.to_dict() if self.account_after is not None else None,
            "notes": list(self.notes),
        }


def _opt_str(value: Any) -> str | None:
    return str(value) if value is not None else None


def _opt_pair_str(pair: tuple[Decimal, Decimal] | None) -> list[str] | None:
    return [str(pair[0]), str(pair[1])] if pair is not None else None


def _signal_to_dict(signal: TradeSignal) -> dict[str, Any]:
    return {
        "ticker": signal.ticker,
        "sector_tag": signal.sector_tag,
        "status": signal.status,
        "decision": signal.decision,
        "entry_range": _opt_pair_str(signal.entry_range),
        "stop_loss": _opt_str(signal.stop_loss),
        "take_profit": _opt_pair_str(signal.take_profit),
        "risk_reward": _opt_str(signal.risk_reward),
        "position_size_eur": _opt_str(signal.position_size_eur),
        "confidence": _opt_str(signal.confidence),
        "ranking_score": _opt_str(signal.ranking_score),
        "time_stop_at": signal.time_stop_at.isoformat() if signal.time_stop_at is not None else None,
        "trace_id": signal.trace_id,
        "warnings": list(signal.warnings),
        "error": signal.error,
        "fundamental_signal": signal.fundamental_signal,
        "technical_signal": signal.technical_signal,
        "synthesizer_fallback": signal.synthesizer_fallback,
        "synthesizer_decision_changed": signal.synthesizer_decision_changed,
        "synthesizer_proposed_decision": signal.synthesizer_proposed_decision,
        "critic_effect": signal.critic_effect.to_dict() if signal.critic_effect is not None else None,
        "estimated_cost_usd": f"{signal.estimated_cost_usd:.6f}" if signal.estimated_cost_usd is not None else None,
        "shares": signal.shares,
        "position_size_usd": str(signal.position_size_usd) if signal.position_size_usd is not None else None,
        "fx_usd_per_eur": str(signal.fx_usd_per_eur) if signal.fx_usd_per_eur is not None else None,
    }
