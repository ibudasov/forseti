"""Black-box acceptance tests for Issue #312 R2/R3: Critic haircuts, blocks, gate, DB & attribution."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

from alembic import command
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy import create_engine, inspect
from sqlmodel import Session

from app.api.backtests import get_backtest_engine, get_backtest_settings
from app.db.backtest_repository import list_trade_backtest_snapshots
from app.db.models import Fundamental, MacroDaily, PriceBar, SectorTag, Security
from app.db.repository import upsert_macro_daily_rows
from app.jobs import housekeeping
from app.main import app, get_analysis_engine
from app.schemas.analyze import AnalyzeResponse
from app.settings import Settings
from app.trust.invariants import RISK_EQUALITY_FIELDS
from scripts.paper_trading import __main__ as cli_main
from scripts.paper_trading.alpaca_client import ALPACA_PAPER_BASE_URL, UnsafeBrokerUrlError, validate_paper_base_url
from scripts.paper_trading.attribution import build_realized_attribution
from scripts.paper_trading.automation import render_auto_markdown, run_screen_and_trade
from scripts.paper_trading.forseti_client import ForsetiApiClient
from scripts.paper_trading.models import (
    BracketOrderPlan,
    CriticSummary,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    SkippedSignal,
    SubmittedOrder,
    TradeSignal,
)
from scripts.paper_trading.planner import (
    build_order_plan,
    compute_critic_haircut_multiplier,
    parse_forseti_payload,
)
from scripts.paper_trading.runner import execute_signals, render_account_status
from tests.fixtures.critic.loader import load_critic_case, run_critic_case
from tests.test_housekeeping import _disposable_database

REPO_ROOT = Path(__file__).resolve().parent.parent
CRITIC_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "critic"
MIGRATION_312_DB = "issue_312_critic_snapshot_migration_test"
REV_0020 = "0020_add_diversified_sector_tags"
REV_0021 = "0021_snapshot_critic_fields"


class _StubBroker:
    def __init__(self, *, buying_power: str = "100000.00") -> None:
        self.account = PaperAccount(
            account_number="PA999888777",
            status="ACTIVE",
            currency="USD",
            buying_power=Decimal(buying_power),
            cash=Decimal(buying_power),
            equity=Decimal(buying_power),
            portfolio_value=Decimal(buying_power),
            last_equity=Decimal(buying_power),
            trading_blocked=False,
            account_blocked=False,
        )
        self.submitted_plans: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
        return self.account

    def list_open_positions(self) -> list[PaperPosition]:
        return []

    def list_open_orders(self) -> list[PaperOrder]:
        return []

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        self.submitted_plans.append(plan)
        return SubmittedOrder(
            order_id=f"ord-{len(self.submitted_plans)}",
            client_order_id=plan.client_order_id,
            symbol=plan.symbol,
            status="accepted",
            qty=str(plan.qty),
            limit_price=f"{plan.limit_price:.2f}",
            leg_count=2,
        )


def _sample_signal_payload(
    *,
    ticker: str = "NVDA",
    entry_range: tuple[float, float] = (100.0, 100.0),
    stop_loss: float = 95.0,
    take_profit: tuple[float, float] = (112.0, 120.0),
    position_size_eur: float = 1000.0,
    shares: int = 10,
    confidence: float = 0.80,
    risk_reward: float = 2.4,
    ranking_score: float | None = None,
    critic_effect: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ticker": ticker,
        "sector_tag": "ai",
        "status": "ok",
        "decision": "trade",
        "entry_range": list(entry_range),
        "stop_loss": stop_loss,
        "take_profit": list(take_profit),
        "risk_reward": risk_reward,
        "position_size_eur": position_size_eur,
        "shares": shares,
        "position_size_usd": float(shares) * entry_range[1],
        "fx_usd_per_eur": 1.10,
        "account_size_eur": 10000.0,
        "confidence": confidence,
        "time_stop_at": "2026-11-02",
        "reasons": ["checklist_passed"],
        "warnings": [],
        "engine_version": "v1.rules.1",
        "trace_id": f"trace-{ticker.lower()}-312",
    }
    if ranking_score is not None:
        payload["ranking_score"] = ranking_score
    if critic_effect is not None:
        payload["critic_effect"] = critic_effect
    return payload


@pytest.mark.parametrize(
    ("case_label", "critic_summary"),
    [
        ("verdict_reject", CriticSummary(status="completed", verdict="reject")),
        ("verdict_revise", CriticSummary(status="completed", verdict="revise")),
        ("verdict_downgrade", CriticSummary(status="completed", verdict="downgrade")),
        ("decision_changed", CriticSummary(status="completed", verdict="accept", decision_changed=True)),
        (
            "proposed_watchlist",
            CriticSummary(status="completed", verdict="accept", proposed_decision="watchlist"),
        ),
        (
            "proposed_no_trade",
            CriticSummary(status="completed", verdict="accept", proposed_decision="no_trade"),
        ),
        (
            "penalty_above_max",
            CriticSummary(
                status="completed",
                verdict="accept",
                applied_confidence_penalty=Decimal("0.1001"),
            ),
        ),
        (
            "penalty_high_0_15",
            CriticSummary(
                status="completed",
                verdict="accept",
                applied_confidence_penalty=Decimal("0.15"),
            ),
        ),
        (
            "penalty_negative",
            CriticSummary(
                status="completed",
                verdict="accept",
                applied_confidence_penalty=Decimal("-0.01"),
            ),
        ),
        (
            "penalty_nan",
            CriticSummary(
                status="completed",
                verdict="accept",
                applied_confidence_penalty=Decimal("NaN"),
            ),
        ),
        (
            "penalty_inf",
            CriticSummary(
                status="completed",
                verdict="accept",
                applied_confidence_penalty=Decimal("Infinity"),
            ),
        ),
        (
            "penalty_with_non_accept_verdict",
            CriticSummary(
                status="completed",
                verdict=None,
                applied_confidence_penalty=Decimal("0.05"),
            ),
        ),
        (
            "reason_violated_hard_rule",
            CriticSummary(status="completed", verdict="accept", reason_codes=("violated_hard_rule",)),
        ),
        (
            "reason_stale_data",
            CriticSummary(status="completed", verdict="accept", reason_codes=("stale_or_incomplete_data",)),
        ),
        (
            "reason_risk_number_mismatch",
            CriticSummary(
                status="completed",
                verdict="accept",
                reason_codes=("guardrail_rejected: risk_number_mismatch",),
            ),
        ),
        (
            "reason_analyst_contradiction",
            CriticSummary(status="completed", verdict="accept", reason_codes=("analyst_contradiction",)),
        ),
        (
            "reason_guardrail_analyst_contradiction",
            CriticSummary(
                status="completed",
                verdict="accept",
                reason_codes=("guardrail_analyst_contradiction",),
            ),
        ),
        (
            "reason_guardrail_rejected_prefix",
            CriticSummary(
                status="completed",
                verdict="accept",
                reason_codes=("guardrail_rejected: memo_claim_mismatch",),
            ),
        ),
        (
            "objection_violated_hard_rule",
            CriticSummary(status="completed", verdict="accept", objection_counts={"violated_hard_rule": 1}),
        ),
        (
            "objection_stale_or_incomplete_data",
            CriticSummary(status="completed", verdict="accept", objection_counts={"stale_or_incomplete_data": 1}),
        ),
        (
            "objection_risk_number_mismatch",
            CriticSummary(status="completed", verdict="accept", objection_counts={"risk_number_mismatch": 1}),
        ),
    ],
)
def test_hard_critic_block_boundary_matrix_blocks_100_percent(case_label: str, critic_summary: CriticSummary):
    assert critic_summary.blocks_auto_execute is True, f"{case_label} must block auto-execute"
    assert critic_summary.is_soft_penalty is False, f"{case_label} must not be soft penalty"
    assert compute_critic_haircut_multiplier(critic_summary, enabled=True) == Decimal("1.0000")

    signal = parse_forseti_payload(_sample_signal_payload())[0]
    blocked_signal = TradeSignal(
        **{
            **signal.__dict__,
            "critic_effect": critic_summary,
        }
    )
    broker = _StubBroker()
    report = execute_signals(
        [blocked_signal],
        broker=broker,
        execute=True,
        require_clean_critic=True,
        risk_config=PortfolioRiskConfig(enable_312_haircut=True),
    )
    assert len(report.results) == 1
    assert report.results[0].outcome == "skipped"
    expected_reason = "critic_hard_block" if critic_summary.hard_safety_block else "critic_penalty_requires_review"
    assert report.results[0].reason == expected_reason
    assert broker.submitted_plans == []

    if critic_summary.hard_safety_block:
        override_report = execute_signals(
            [blocked_signal],
            broker=broker,
            execute=True,
            require_clean_critic=False,
            risk_config=PortfolioRiskConfig(enable_312_haircut=True),
        )
        assert override_report.results[0].outcome == "skipped"
        assert override_report.results[0].reason == "critic_hard_block"
        assert broker.submitted_plans == []


@pytest.mark.parametrize(
    ("fixture_name", "expected_penalty", "expected_multiplier", "expected_qty"),
    [
        ("technical_high_risk_flag.json", Decimal("0.05"), Decimal("0.7500"), 7),
        ("technical_conflict_on_trade.json", Decimal("0.10"), Decimal("0.5000"), 5),
    ],
)
def test_soft_critic_fixtures_apply_graded_haircut_and_preserve_analyze_risk_fields(
    fixture_name: str,
    expected_penalty: Decimal,
    expected_multiplier: Decimal,
    expected_qty: int,
):
    case = load_critic_case(CRITIC_FIXTURE_DIR / fixture_name)
    case_result = run_critic_case(case)
    assert case_result.passed is True
    assert case_result.effect is not None
    effect = case_result.effect

    assert effect.verdict == "accept"
    assert effect.final_decision == "trade"
    assert effect.decision_changed is False
    assert effect.reason_codes == ["guardrail_confidence_penalty"]
    assert Decimal(str(effect.applied_confidence_penalty)) == expected_penalty

    raw_payload = _sample_signal_payload(
        shares=10,
        position_size_eur=1000.0,
        critic_effect=effect.model_dump(mode="json"),
    )
    baseline_response = AnalyzeResponse(**{
        k: raw_payload[k]
        for k in (
            "ticker",
            "decision",
            "entry_range",
            "stop_loss",
            "take_profit",
            "risk_reward",
            "position_size_eur",
            "shares",
            "position_size_usd",
            "fx_usd_per_eur",
            "account_size_eur",
            "confidence",
            "reasons",
            "warnings",
            "engine_version",
            "trace_id",
        )
    })
    baseline_risk_snapshot = {f: getattr(baseline_response, f) for f in RISK_EQUALITY_FIELDS}

    signal = parse_forseti_payload(raw_payload)[0]
    assert signal.critic_effect is not None
    assert signal.critic_effect.blocks_auto_execute is False
    assert signal.critic_effect.is_soft_penalty is True

    # Gate OFF -> baseline qty=10, multiplier=1.0000
    unhaircutted = build_order_plan(signal, apply_critic_haircut=False)
    assert isinstance(unhaircutted, BracketOrderPlan)
    assert unhaircutted.qty == 10
    assert unhaircutted.critic_haircut_multiplier == Decimal("1.0000")

    # Gate ON -> floor(10 * multiplier), scaled position_size_eur, AnalyzeResponse risk fields untouched
    haircutted = build_order_plan(signal, apply_critic_haircut=True)
    assert isinstance(haircutted, BracketOrderPlan)
    assert haircutted.qty == expected_qty
    assert haircutted.critic_haircut_multiplier == expected_multiplier
    assert haircutted.critic_verdict == "accept"
    assert haircutted.critic_penalty == expected_penalty
    expected_eur = (Decimal("1000.0") * Decimal(expected_qty) / Decimal("10")).quantize(Decimal("0.01"))
    assert haircutted.position_size_eur == expected_eur
    assert {f: getattr(baseline_response, f) for f in RISK_EQUALITY_FIELDS} == baseline_risk_snapshot


def test_soft_critic_pass_verdict_and_below_min_size_skip():
    # "pass" alias is supported alongside canonical "accept"
    pass_payload = _sample_signal_payload(
        shares=1,
        entry_range=(500.0, 500.0),
        stop_loss=480.0,
        take_profit=(550.0, 580.0),
        position_size_eur=500.0,
        critic_effect={
            "verdict": "pass",
            "status": "completed",
            "applied_confidence_penalty": 0.05,
            "decision_changed": False,
            "proposed_decision": "trade",
            "reason_codes": ["guardrail_confidence_penalty"],
        },
    )
    signal = parse_forseti_payload(pass_payload)[0]
    assert signal.critic_effect is not None
    assert signal.critic_effect.is_soft_penalty is True
    assert compute_critic_haircut_multiplier(signal.critic_effect, enabled=True) == Decimal("0.7500")

    skipped = build_order_plan(signal, apply_critic_haircut=True)
    assert isinstance(skipped, SkippedSignal)
    assert skipped.reason == "critic_haircut_below_min_size"
    assert skipped.is_error is False


def test_309_validation_gate_defaults_cli_and_stage1_to_stage2_propagation(tmp_path: Path, monkeypatch):
    default_cfg = PortfolioRiskConfig.from_env({})
    assert default_cfg.enable_312_ranking is True
    assert default_cfg.enable_312_haircut is False
    assert default_cfg.uses_312_ranking is True
    assert PortfolioRiskConfig.from_env({"PAPER_ENABLE_312_RANKING": "false"}).enable_312_ranking is False

    # Paper-only URL enforcement remains strict
    assert validate_paper_base_url(ALPACA_PAPER_BASE_URL) == ALPACA_PAPER_BASE_URL
    for unsafe in ("https://api.alpaca.markets", "http://paper-api.alpaca.markets", "https://evil.example.com"):
        with pytest.raises(UnsafeBrokerUrlError):
            validate_paper_base_url(unsafe)

    # --input-file honors ranking_score by default (#309-promoted), ignores it when --disable-312-ranking is set
    input_file = tmp_path / "signals.json"
    input_file.write_text(
        json.dumps(
            [
                _sample_signal_payload(ticker="AAA", risk_reward=3.0, confidence=0.95, ranking_score=0.20),
                _sample_signal_payload(ticker="ZZZ", risk_reward=1.8, confidence=0.65, ranking_score=0.95),
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("PAPER_ENABLE_312_RANKING", raising=False)
    monkeypatch.delenv("PAPER_ENABLE_312_HAIRCUT", raising=False)
    monkeypatch.delenv("PAPER_SLOT_RANKING", raising=False)

    parser = cli_main.build_parser()
    with pytest.raises(ValueError, match="Cannot pass both --enable-312-ranking and --disable-312-ranking"):
        cli_main._resolve_risk_config(
            parser.parse_args(
                ["--input-file", str(input_file), "--enable-312-ranking", "--disable-312-ranking"]
            )
        )

    args_default = parser.parse_args(["--input-file", str(input_file), "--skip-broker-check"])
    report_default = cli_main._execute_input_file_signals(
        args=args_default,
        broker=None,
        time_in_force="gtc",
        forseti_url="http://127.0.0.1:8000",
        bearer_token=None,
        pending_snapshot_dir=None,
        risk_config=cli_main._resolve_risk_config(args_default),
        stale_gtc_sessions=None,
    )
    assert [r.ticker for r in report_default.results] == ["ZZZ", "AAA"]

    args_off = parser.parse_args(
        ["--input-file", str(input_file), "--skip-broker-check", "--disable-312-ranking"]
    )
    report_off = cli_main._execute_input_file_signals(
        args=args_off,
        broker=None,
        time_in_force="gtc",
        forseti_url="http://127.0.0.1:8000",
        bearer_token=None,
        pending_snapshot_dir=None,
        risk_config=cli_main._resolve_risk_config(args_off),
        stale_gtc_sessions=None,
    )
    # With --disable-312-ranking, ranking_score is ignored -> AAA (3.0 * 0.95) beats ZZZ (1.8 * 0.65)
    assert [r.ticker for r in report_off.results] == ["AAA", "ZZZ"]

    monkeypatch.setenv("PAPER_ENABLE_312_RANKING", "false")
    args_on = parser.parse_args(["--input-file", str(input_file), "--skip-broker-check", "--enable-312-ranking"])
    report_on = cli_main._execute_input_file_signals(
        args=args_on,
        broker=None,
        time_in_force="gtc",
        forseti_url="http://127.0.0.1:8000",
        bearer_token=None,
        pending_snapshot_dir=None,
        risk_config=cli_main._resolve_risk_config(args_on),
        stale_gtc_sessions=None,
    )
    # With --enable-312-ranking, ranking_score is parsed -> ZZZ (0.95) beats AAA (0.20)
    assert [r.ticker for r in report_on.results] == ["ZZZ", "AAA"]

    # --screening ignores ranking_score when gate is off
    screening_payload = {
        "generated_at": "2026-09-08T12:00:00Z",
        "engine_version": "v1.rules.1",
        "items": [
            _sample_signal_payload(ticker="AAA", risk_reward=3.0, confidence=0.95, ranking_score=0.20),
            _sample_signal_payload(ticker="ZZZ", risk_reward=1.8, confidence=0.65, ranking_score=0.95),
        ],
    }
    parsed_off = parse_forseti_payload(screening_payload, include_ranking_score=False)
    assert all(sig.ranking_score is None for sig in parsed_off)

    # Stage 1 -> Stage 2 propagation in automation.run_screen_and_trade is gated by uses_312_ranking
    class _StubForseti:
        def screen_universe(self, **_kwargs):
            return screening_payload

        def analyze_ticker(self, ticker, **_kwargs):
            if ticker == "AAA":
                return _sample_signal_payload(ticker="AAA", risk_reward=3.0, confidence=0.95, ranking_score=None)
            return _sample_signal_payload(
                ticker="ZZZ",
                risk_reward=1.8,
                confidence=0.65,
                ranking_score=None,
                critic_effect={
                    "verdict": "accept",
                    "status": "completed",
                    "applied_confidence_penalty": 0.10,
                    "decision_changed": False,
                    "proposed_decision": "trade",
                    "reason_codes": ["guardrail_confidence_penalty"],
                },
            )

    broker = _StubBroker()
    auto_off = run_screen_and_trade(
        forseti=_StubForseti(),
        broker=broker,
        execute=False,
        require_clean_critic=True,
        risk_config=PortfolioRiskConfig(enable_312_ranking=False, enable_312_haircut=False),
        manage_lifecycle=False,
    )
    assert all(sig.ranking_score is None for sig in auto_off.analyzed_signals)
    assert auto_off.execution_report is not None
    assert [r.ticker for r in auto_off.execution_report.results] == ["AAA", "ZZZ"]
    zzz_off = next(r for r in auto_off.execution_report.results if r.ticker == "ZZZ")
    assert zzz_off.plan is not None and zzz_off.plan.qty == 10

    auto_on = run_screen_and_trade(
        forseti=_StubForseti(),
        broker=broker,
        execute=False,
        require_clean_critic=True,
        risk_config=PortfolioRiskConfig(enable_312_ranking=True, enable_312_haircut=True),
        manage_lifecycle=False,
    )
    by_ticker_on = {sig.ticker: sig for sig in auto_on.analyzed_signals}
    assert by_ticker_on["ZZZ"].ranking_score == Decimal("0.95")
    assert by_ticker_on["AAA"].ranking_score == Decimal("0.20")
    assert auto_on.execution_report is not None
    assert [r.ticker for r in auto_on.execution_report.results] == ["ZZZ", "AAA"]
    zzz_on = next(r for r in auto_on.execution_report.results if r.ticker == "ZZZ")
    assert zzz_on.plan is not None and zzz_on.plan.qty == 5
    assert zzz_on.plan.critic_haircut_multiplier == Decimal("0.5000")


def test_309_gate_cli_screening_e2e_and_ops_workflow_defaults(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("PAPER_ENABLE_312_RANKING", raising=False)
    monkeypatch.delenv("PAPER_ENABLE_312_HAIRCUT", raising=False)
    monkeypatch.delenv("PAPER_SLOT_RANKING", raising=False)

    screening_payload = {
        "generated_at": "2026-09-08T12:00:00Z",
        "engine_version": "v1.rules.1",
        "items": [
            _sample_signal_payload(ticker="AAA", risk_reward=3.0, confidence=0.95, ranking_score=0.20),
            _sample_signal_payload(ticker="ZZZ", risk_reward=1.8, confidence=0.65, ranking_score=0.95),
        ],
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/screening":
            return httpx.Response(200, json=screening_payload)
        return httpx.Response(404)

    monkeypatch.setattr(
        cli_main,
        "ForsetiApiClient",
        lambda base_url, bearer_token=None, **kw: ForsetiApiClient(
            base_url,
            bearer_token=bearer_token,
            transport=httpx.MockTransport(_handler),
            **kw,
        ),
    )

    out_default = tmp_path / "screen-default.json"
    exit_default = cli_main.main(
        [
            "--screening",
            "--skip-broker-check",
            "--forseti-url",
            "https://forseti.local",
            "--json",
            "--output",
            str(out_default),
        ]
    )
    assert exit_default == 0
    res_default = json.loads(out_default.read_text(encoding="utf-8"))["results"]
    assert [item["ticker"] for item in res_default] == ["ZZZ", "AAA"]
    assert [item["ranking_score"] for item in res_default] == ["0.95", "0.2"]

    out_off = tmp_path / "screen-off.json"
    exit_off = cli_main.main(
        [
            "--screening",
            "--skip-broker-check",
            "--disable-312-ranking",
            "--forseti-url",
            "https://forseti.local",
            "--json",
            "--output",
            str(out_off),
        ]
    )
    assert exit_off == 0
    res_off = json.loads(out_off.read_text(encoding="utf-8"))["results"]
    assert [item["ticker"] for item in res_off] == ["AAA", "ZZZ"]
    assert [item["ranking_score"] for item in res_off] == ["2.85", "1.17"]

    monkeypatch.setenv("PAPER_ENABLE_312_RANKING", "false")
    for flag_args, tag in (
        (["--enable-312-ranking"], "flag"),
        (["--slot-ranking", "cross_sectional_rs"], "slot"),
    ):
        out_on = tmp_path / f"screen-on-{tag}.json"
        exit_on = cli_main.main(
            [
                "--screening",
                "--skip-broker-check",
                "--forseti-url",
                "https://forseti.local",
                "--json",
                "--output",
                str(out_on),
                *flag_args,
            ]
        )
        assert exit_on == 0
        res_on = json.loads(out_on.read_text(encoding="utf-8"))["results"]
        assert [item["ticker"] for item in res_on] == ["ZZZ", "AAA"]
        assert [item["ranking_score"] for item in res_on] == ["0.95", "0.2"]

    ops_text = (REPO_ROOT / ".github" / "workflows" / "ops.yml").read_text(encoding="utf-8")
    for gated_token in (
        "--enable-312-ranking",
        "--enable-312-haircut",
        "--slot-ranking cross_sectional_rs",
        "cross_sectional_rs",
        "PAPER_ENABLE_312_RANKING",
        "PAPER_ENABLE_312_HAIRCUT",
    ):
        assert gated_token not in ops_text


def test_alembic_0021_upgrade_downgrade_and_single_head():
    config = housekeeping._alembic_config("postgresql://unused/db")
    script = ScriptDirectory.from_config(config)
    heads = script.get_heads()
    assert heads == [REV_0021]
    rev = script.get_revision(REV_0021)
    assert rev is not None
    assert rev.down_revision == REV_0020

    with _disposable_database(MIGRATION_312_DB) as db_url:
        alembic_cfg = housekeeping._alembic_config(db_url)
        engine = create_engine(db_url)
        try:
            command.upgrade(alembic_cfg, REV_0020)
            assert housekeeping._current_revision(db_url) == REV_0020
            with engine.connect() as conn:
                cols_0020 = {c["name"] for c in inspect(conn).get_columns("trade_backtest_snapshots")}
                assert "critic_verdict" not in cols_0020
                assert "critic_penalty" not in cols_0020
                assert "critic_haircut_multiplier" not in cols_0020

            command.upgrade(alembic_cfg, REV_0021)
            assert housekeeping._current_revision(db_url) == REV_0021
            with engine.connect() as conn:
                cols_0021 = {c["name"] for c in inspect(conn).get_columns("trade_backtest_snapshots")}
                assert {"critic_verdict", "critic_penalty", "critic_haircut_multiplier"} <= cols_0021

            command.downgrade(alembic_cfg, REV_0020)
            assert housekeeping._current_revision(db_url) == REV_0020
            with engine.connect() as conn:
                cols_down = {c["name"] for c in inspect(conn).get_columns("trade_backtest_snapshots")}
                assert "critic_verdict" not in cols_down
                assert "critic_penalty" not in cols_down
                assert "critic_haircut_multiplier" not in cols_down

            command.upgrade(alembic_cfg, REV_0021)
            assert housekeeping._current_revision(db_url) == REV_0021
        finally:
            engine.dispose()


def _seed_snapshot_market_data(db_engine) -> tuple[date, date]:
    with Session(db_engine) as session:
        sec = Security(ticker="NVDA", name="NVIDIA", exchange="NASDAQ", sector_tag=SectorTag.ai)
        session.add(sec)
        session.commit()
        session.refresh(sec)
        assert sec.id is not None

        days: list[date] = []
        curr = date(2025, 1, 2)
        while len(days) < 230:
            if curr.weekday() < 5:
                days.append(curr)
            curr += timedelta(days=1)

        bars = [
            PriceBar(
                security_id=sec.id,
                bar_date=d,
                open=Decimal("100") + Decimal("0.20") * Decimal(i),
                high=Decimal("101") + Decimal("0.20") * Decimal(i),
                low=Decimal("99") + Decimal("0.20") * Decimal(i),
                close=Decimal("100") + Decimal("0.20") * Decimal(i),
                volume=1_500_000,
            )
            for i, d in enumerate(days)
        ]
        session.add_all(bars)
        session.add(
            Fundamental(
                security_id=sec.id,
                as_of_date=days[0],
                revenue_growth=Decimal("0.30"),
                fcf=Decimal("5000000000.00"),
                debt_to_equity=Decimal("0.30"),
                eps_trend=Decimal("0.20"),
                margins=Decimal("0.25"),
                raw_payload={},
            )
        )
        session.commit()
        upsert_macro_daily_rows(
            [MacroDaily(obs_date=days[-1], vix=Decimal("16.0"), eur_usd=Decimal("1.10"))],
            engine=db_engine,
        )
        return days[0], days[-1]


def test_trade_snapshots_api_roundtrip_top_level_fallback_and_idempotent_replay(db_engine):
    start_date, as_of_date = _seed_snapshot_market_data(db_engine)
    local_settings = Settings(_env_file=None, APP_ENV="local", BACKTEST_REQUIRE_AUTH=False)
    app.dependency_overrides[get_backtest_engine] = lambda: db_engine
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    app.dependency_overrides[get_backtest_settings] = lambda: local_settings

    try:
        client = TestClient(app)

        # 1) Explicit top-level critic fields + idempotent replay
        top_payload = {
            "client_order_id": "forseti-nvda-312-top",
            "account_mode": "paper",
            "ticker": "NVDA",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
            "critic_verdict": "accept",
            "critic_penalty": "0.0500",
            "critic_haircut_multiplier": "0.7500",
            "order_plan": {"symbol": "NVDA", "qty": 7, "limit_price": "120.00"},
        }
        resp1 = client.post("/backtests/trade-snapshots", json=top_payload)
        assert resp1.status_code == 200
        body1 = resp1.json()
        assert body1["critic_verdict"] == "accept"
        assert Decimal(body1["critic_penalty"]) == Decimal("0.0500")
        assert Decimal(body1["critic_haircut_multiplier"]) == Decimal("0.7500")

        # Idempotent replay on same client_order_id
        resp_replay = client.post("/backtests/trade-snapshots", json=top_payload)
        assert resp_replay.status_code == 200
        assert resp_replay.json()["id"] == body1["id"]

        # 2) Fallback extraction from order_plan when top-level critic fields omitted
        fallback_payload = {
            "client_order_id": "forseti-nvda-312-fallback",
            "account_mode": "paper",
            "ticker": "NVDA",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
            "order_plan": {
                "symbol": "NVDA",
                "qty": 5,
                "limit_price": "120.00",
                "critic_verdict": "accept",
                "critic_penalty": "0.1000",
                "critic_haircut_multiplier": "0.5000",
            },
        }
        resp2 = client.post("/backtests/trade-snapshots", json=fallback_payload)
        assert resp2.status_code == 200
        body2 = resp2.json()
        assert body2["critic_verdict"] == "accept"
        assert Decimal(body2["critic_penalty"]) == Decimal("0.1000")
        assert Decimal(body2["critic_haircut_multiplier"]) == Decimal("0.5000")

        listed = client.get("/backtests/trade-snapshots", params={"ticker": "NVDA"})
        assert listed.status_code == 200
        items_by_cid = {item["client_order_id"]: item for item in listed.json()["items"]}
        assert set(items_by_cid) == {"forseti-nvda-312-top", "forseti-nvda-312-fallback"}
        assert Decimal(items_by_cid["forseti-nvda-312-fallback"]["critic_haircut_multiplier"]) == Decimal("0.5000")

        db_rows = list_trade_backtest_snapshots(ticker="NVDA", engine=db_engine)
        assert len(db_rows) == 2
    finally:
        app.dependency_overrides.clear()


def test_realized_attribution_by_critic_haircut_cohorts_and_redaction_audit():
    t0 = datetime(2026, 9, 8, 14, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 9, 10, 15, 0, tzinfo=timezone.utc)

    def _entry_and_exit(idx: int, ticker: str, cid: str, qty: str, exit_px: str) -> PaperOrder:
        return PaperOrder(
            order_id=f"buy-{idx}",
            client_order_id=cid,
            symbol=ticker,
            side="buy",
            order_type="limit",
            qty=qty,
            status="filled",
            time_in_force="gtc",
            limit_price="100.00",
            created_at=t0,
            filled_at=t0,
            filled_qty=Decimal(qty),
            filled_avg_price=Decimal("100.00"),
            order_class="bracket",
            legs=(
                PaperOrder(
                    order_id=f"sell-{idx}",
                    client_order_id=f"{cid}-tp1",
                    symbol=ticker,
                    side="sell",
                    order_type="limit",
                    qty=qty,
                    status="filled",
                    time_in_force="gtc",
                    limit_price=exit_px,
                    created_at=t0,
                    filled_at=t1,
                    filled_qty=Decimal(qty),
                    filled_avg_price=Decimal(exit_px),
                ),
            ),
        )

    closed_orders = [
        _entry_and_exit(1, "CLN", "forseti-cln-1", "10", "110.00"),
        _entry_and_exit(2, "HCT", "forseti-hct-1", "5", "110.00"),
        _entry_and_exit(3, "PEN", "forseti-pen-1", "10", "95.00"),
        _entry_and_exit(4, "UNK", "forseti-unk-1", "4", "105.00"),
    ]
    snapshots = [
        {
            "client_order_id": "forseti-cln-1",
            "critic_verdict": "accept",
            "critic_penalty": "0.0000",
            "critic_haircut_multiplier": "1.0000",
            "order_plan": {"critic_cohort": "clean", "stop_loss_price": "95.00", "take_profit_price": "110.00"},
        },
        {
            "client_order_id": "forseti-hct-1",
            "critic_verdict": "accept",
            "critic_penalty": "0.1000",
            "critic_haircut_multiplier": "0.5000",
            "order_plan": {"critic_cohort": "clean", "stop_loss_price": "95.00", "take_profit_price": "110.00"},
        },
        {
            "client_order_id": "forseti-pen-1",
            "critic_verdict": "revise",
            "critic_penalty": "0.1500",
            "critic_haircut_multiplier": "1.0000",
            "order_plan": {"critic_cohort": "penalized", "stop_loss_price": "95.00", "take_profit_price": "110.00"},
        },
    ]

    summary = build_realized_attribution(
        closed_orders=closed_orders,
        fill_activities=(),
        open_positions=(),
        open_orders=(),
        snapshots=snapshots,
        trading_date_et=date(2026, 9, 10),
    )
    assert set(summary.by_critic_haircut) == {"clean", "haircutted", "penalized_unhaircutted", "unknown"}
    assert summary.by_critic_haircut["clean"]["count"] == 1
    assert summary.by_critic_haircut["clean"]["realized_pnl_usd"] == "100.00"
    assert summary.by_critic_haircut["haircutted"]["count"] == 1
    assert summary.by_critic_haircut["haircutted"]["realized_pnl_usd"] == "50.00"
    assert summary.by_critic_haircut["penalized_unhaircutted"]["count"] == 1
    assert summary.by_critic_haircut["penalized_unhaircutted"]["realized_pnl_usd"] == "-50.00"
    assert summary.by_critic_haircut["unknown"]["count"] == 1
    assert summary.by_critic_haircut["unknown"]["realized_pnl_usd"] == "20.00"

    # Redaction audit on render_auto_markdown and render_account_status
    fake_key = "PK" + "ABCDEFGHIJKLMNOP12"
    fake_bearer = "Bearer " + "example-bearer-val"
    fake_jwt = "eyJ" + "examplehdr." + "examplepay." + "examplesig"
    secret_tokens = [
        fake_key,
        fake_bearer,
        fake_jwt,
        "https://private-cloud-run-999.run.app/internal",
        "secret-trader@example.com",
        "987654321012",
    ]
    account = PaperAccount(
        account_number="987654321012",
        status="ACTIVE",
        currency="USD",
        buying_power=Decimal("50000.00"),
        cash=Decimal("50000.00"),
        equity=Decimal("50000.00"),
        portfolio_value=Decimal("50000.00"),
        trading_blocked=False,
        account_blocked=False,
    )
    status_text = render_account_status(account, [], [], attribution=summary)
    for token in secret_tokens:
        assert token not in status_text

    class _LeakyForseti:
        def screen_universe(self, **_kwargs):
            return {
                "generated_at": "2026-09-08T12:00:00Z",
                "engine_version": "v1.rules.1",
                "items": [],
            }

        def list_trade_snapshot_items(self, **_kwargs):
            raise httpx.HTTPError(" ".join(secret_tokens))

    auto_report = run_screen_and_trade(
        forseti=_LeakyForseti(),
        broker=_StubBroker(),
        execute=False,
        manage_lifecycle=False,
    )
    markdown = render_auto_markdown(auto_report)
    for token in secret_tokens:
        assert token not in markdown
