"""Independent Gate 2 empirical challenger & regression tests for Issue #312."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import random
from typing import Any

import pytest

from app.db.models import Fundamental, PriceBar, TechnicalFeature
from app.schemas.backtest import BacktestStrategyConfig
from app.services.backtest.ablation import run_312_ablation
from app.services.backtest.config import compute_strategy_config_hash
from app.services.backtest.data_loader import BacktestDataset, TickerMarketData
from app.services.ranking import (
    RankingCandidate,
    compute_quality_score,
    compute_rs_momentum,
    compute_trend_strength,
    rank_candidates,
)
from scripts.paper_trading.attribution import build_realized_attribution
from scripts.paper_trading.automation import DetailedAutoRunReport, render_auto_markdown
from scripts.paper_trading.models import (
    BracketOrderPlan,
    CriticSummary,
    ExecutionItemResult,
    ExecutionReport,
    PaperAccount,
    PaperOrder,
    PortfolioRiskConfig,
    SubmittedOrder,
    TradeSignal,
    redact_public_text,
)
from scripts.paper_trading.planner import (
    build_order_plan,
    build_order_plans,
    compute_critic_haircut_multiplier,
    parse_forseti_payload,
)
from scripts.paper_trading.portfolio_risk import (
    SlotCandidate,
    compute_candidate_ranking_score,
    rank_trade_candidates,
)
from scripts.paper_trading.runner import execute_signals


def _make_bars(
    start_price: float,
    step: float,
    count: int,
    *,
    flat: bool = False,
    start_date: date = date(2025, 1, 2),
) -> list[PriceBar]:
    bars: list[PriceBar] = []
    cur = start_date
    price = start_price
    for _ in range(count):
        while cur.weekday() >= 5:
            cur += timedelta(days=1)
        p = max(0.01, price) if start_price > 0 else price
        if flat:
            open_p = high_p = low_p = close_p = Decimal(str(round(p, 4)))
        else:
            open_p = Decimal(str(round(p * 0.995, 4)))
            high_p = Decimal(str(round(p * 1.015, 4)))
            low_p = Decimal(str(round(p * 0.985, 4)))
            close_p = Decimal(str(round(p, 4)))
        bars.append(
            PriceBar(
                security_id=1,
                bar_date=cur,
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=1_000_000,
            )
        )
        price += step
        cur += timedelta(days=1)
    return bars


def _sample_signal_payload(
    *,
    ticker: str = "NVDA",
    shares: int = 4,
    entry_range: list[float] | None = None,
    stop_loss: float = 90.0,
    take_profit: list[float] | None = None,
    position_size_eur: float = 400.0,
    critic_effect: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "decision": "trade",
        "status": "ok",
        "entry_range": entry_range or [98.0, 100.0],
        "stop_loss": stop_loss,
        "take_profit": take_profit or [120.0, 130.0],
        "risk_reward": 2.0,
        "position_size_eur": position_size_eur,
        "shares": shares,
        "position_size_usd": float(shares * 100),
        "fx_usd_per_eur": 1.0,
        "account_size_eur": 10000.0,
        "confidence": 0.80,
        "time_stop_at": "2027-02-01",
        "trace_id": "trace-challenger-001",
        "warnings": [],
        "critic_effect": critic_effect,
    }


class _StubBroker:
    def __init__(self) -> None:
        self.submitted: list[BracketOrderPlan] = []

    def get_account(self) -> PaperAccount:
        return PaperAccount(
            account_number="PA3CHALLENGER",
            status="ACTIVE",
            currency="USD",
            buying_power=Decimal("10000.00"),
            cash=Decimal("10000.00"),
            equity=Decimal("10000.00"),
            portfolio_value=Decimal("10000.00"),
            trading_blocked=False,
            account_blocked=False,
        )

    def list_open_positions(self) -> list[Any]:
        return []

    def list_open_orders(self) -> list[Any]:
        return []

    def submit_bracket_order(self, plan: BracketOrderPlan) -> SubmittedOrder:
        self.submitted.append(plan)
        return SubmittedOrder(
            order_id=f"oid-{plan.symbol}",
            client_order_id=plan.client_order_id,
            symbol=plan.symbol,
            status="accepted",
            qty=str(plan.qty),
            limit_price=str(plan.limit_price),
        )


def test_ranking_permutation_invariance_extremes_and_all_missing():
    candidates = [
        RankingCandidate(
            "AAA",
            risk_reward=Decimal("2.5"),
            confidence=Decimal("0.8"),
            checklist_score=10,
            rs_momentum=Decimal("3.2"),
            trend_strength=Decimal("0.15"),
        ),
        RankingCandidate(
            "BBB",
            risk_reward=Decimal("2.5"),
            confidence=Decimal("0.8"),
            checklist_score=10,
            rs_momentum=Decimal("3.2"),
            trend_strength=Decimal("0.15"),
        ),
        RankingCandidate("DDD", risk_reward=None, confidence=None, checklist_score=None),
        RankingCandidate(
            "FFF",
            risk_reward=Decimal("1e30"),
            confidence=Decimal("0.99"),
            checklist_score=11,
            rs_momentum=Decimal("1e30"),
            trend_strength=Decimal("1e30"),
        ),
        RankingCandidate(
            "GGG",
            risk_reward=Decimal("-1e30"),
            confidence=Decimal("0.5"),
            checklist_score=-1,
            rs_momentum=Decimal("-1e30"),
            trend_strength=Decimal("-1e30"),
        ),
        RankingCandidate(
            "HHH",
            risk_reward=Decimal("NaN"),
            confidence=Decimal("NaN"),
            checklist_score=9,
            rs_momentum=Decimal("Inf"),
            trend_strength=Decimal("-Inf"),
        ),
        RankingCandidate(
            "III",
            risk_reward=float("nan"),
            confidence=float("inf"),
            bars=_make_bars(100.0, 0.0, 200, flat=True),
            sma_200=Decimal("100"),
        ),
        RankingCandidate(
            "JJJ",
            risk_reward=Decimal("0"),
            confidence=Decimal("0"),
            checklist_score=0,
            bars=_make_bars(-10.0, -1.0, 20),
            sma_200=Decimal("0"),
        ),
        RankingCandidate(
            "MMM",
            risk_reward=Decimal("2.0"),
            confidence=Decimal("0.6"),
            checklist_score=True,  # type: ignore[arg-type]
        ),
    ]
    baseline = rank_candidates(candidates)
    baseline_sig = [(r.ticker, r.ranking_score, r.cross_sectional_rank) for r in baseline]

    rng = random.Random(312)
    for _ in range(15):
        shuffled = list(candidates)
        rng.shuffle(shuffled)
        got = rank_candidates(shuffled)
        assert [(r.ticker, r.ranking_score, r.cross_sectional_rank) for r in got] == baseline_sig

    for item in baseline:
        assert item.ranking_score.is_finite()
        assert Decimal("0.000000") <= item.ranking_score <= Decimal("1.000000")

    missing = rank_candidates([RankingCandidate("ZEBRA"), RankingCandidate("ALPHA"), RankingCandidate("MID")])
    assert [(r.ticker, r.ranking_score, r.cross_sectional_rank) for r in missing] == [
        ("ALPHA", Decimal("0.000000"), 1),
        ("MID", Decimal("0.000000"), 2),
        ("ZEBRA", Decimal("0.000000"), 3),
    ]
    assert compute_rs_momentum(_make_bars(100.0, 0.0, 30, flat=True)) == Decimal("0")
    assert compute_trend_strength(Decimal("-10"), Decimal("100")) is None
    assert compute_trend_strength(Decimal("100"), Decimal("0")) is None
    assert compute_quality_score(True) is None  # type: ignore[arg-type]


def _build_synthetic_ablation_dataset(*, as_of_date: date, extra_crash: bool = False) -> BacktestDataset:
    import exchange_calendars as xcals  # type: ignore[import-untyped]

    cal = xcals.get_calendar("XNYS")
    all_sessions = [ts.date() for ts in cal.sessions if date(2024, 1, 2) <= ts.date() <= as_of_date]
    start_date = all_sessions[220]
    eval_sessions = tuple(d for d in all_sessions if d >= start_date)
    extra_sessions = [ts.date() for ts in cal.sessions if ts.date() > as_of_date][:25] if extra_crash else []

    specs = [
        ("TECH1", "ai", 100.0, 0.30, 0.15, 0.15, 0.10),
        ("TECH2", "ai", 80.0, 0.22, 0.15, 0.12, -0.05),
        ("DEF1", "defence", 90.0, 0.24, 0.15, 0.14, 0.10),
        ("DEF2", "defence", 60.0, 0.18, 0.02, 0.03, -0.05),
        ("NRG1", "nuclear", 70.0, 0.32, 0.15, 0.18, 0.10),
    ]
    tickers_data: dict[str, TickerMarketData] = {}
    for sec_idx, (ticker, sector, base_px, drift, rev_g, margins, eps_tr) in enumerate(specs, start=1):
        bars, bar_by_date, tech_features = _build_ticker_series(
            sec_idx=sec_idx,
            all_sessions=all_sessions,
            extra_sessions=extra_sessions,
            base_px=base_px,
            drift=drift,
        )
        fund = Fundamental(
            security_id=sec_idx,
            as_of_date=all_sessions[0],
            revenue_growth=Decimal(str(rev_g)),
            fcf=Decimal("500000000"),
            debt_to_equity=Decimal("0.30"),
            eps_trend=Decimal(str(eps_tr)),
            margins=Decimal(str(margins)),
            raw_payload={},
        )
        tickers_data[ticker] = TickerMarketData(
            ticker=ticker,
            sector_tag=sector,
            is_active=True,
            bars=tuple(bars),
            bar_dates=tuple(b.bar_date for b in bars),
            bar_by_date=bar_by_date,
            stored_features_by_date={tf.as_of_date: tf for tf in tech_features},
            earnings_dates=(),
            earnings_by_date={},
            has_projected_observations=False,
            fundamental_observations=(),
            fundamentals=(fund,),
            fundamental_dates=(fund.as_of_date,),
        )

    macro_dates = [all_sessions[0]]
    macro_vix: dict[date, Decimal | None] = {all_sessions[0]: Decimal("16.0")}
    if extra_crash and extra_sessions:
        macro_dates.append(extra_sessions[0])
        macro_vix[extra_sessions[0]] = Decimal("80.0")

    return BacktestDataset(
        start_date=start_date,
        as_of_date=as_of_date,
        sessions=eval_sessions,
        tickers=tickers_data,
        macro_dates=tuple(macro_dates),
        macro_vix_by_date=macro_vix,
    )


def _build_ticker_series(
    *,
    sec_idx: int,
    all_sessions: list[date],
    extra_sessions: list[date],
    base_px: float,
    drift: float,
) -> tuple[list[PriceBar], dict[date, PriceBar], list[TechnicalFeature]]:
    bars: list[PriceBar] = []
    bar_by_date: dict[date, PriceBar] = {}
    tech_features: list[TechnicalFeature] = []
    px = base_px
    for i, d in enumerate(all_sessions):
        if i < 200:
            px += drift
            h_m, l_m = 1.015, 0.985
        elif 250 <= i <= 270:
            px = max(base_px * 0.6, px - drift * 3.0)
            h_m, l_m = 1.01, 0.95
        else:
            px += drift * 1.1
            h_m, l_m = 1.02, 0.975
        bar = PriceBar(
            security_id=sec_idx,
            bar_date=d,
            open=Decimal(str(round(px * 0.998, 2))),
            high=Decimal(str(round(px * h_m, 2))),
            low=Decimal(str(round(px * l_m, 2))),
            close=Decimal(str(round(px, 2))),
            volume=2_000_000 + i * 1000,
        )
        bars.append(bar)
        bar_by_date[d] = bar
        if i >= 200:
            c200_start = i - 199
            c50_start = i - 49
            c200 = [float(b.close) for b in bars[c200_start : i + 1]]  # noqa: E203
            c50 = [float(b.close) for b in bars[c50_start : i + 1]]  # noqa: E203
            tech_features.append(
                TechnicalFeature(
                    security_id=sec_idx,
                    as_of_date=d,
                    rsi_14=Decimal("55.0"),
                    sma_50=Decimal(str(round(sum(c50) / 50, 4))),
                    sma_200=Decimal(str(round(sum(c200) / 200, 4))),
                    volume_trend=Decimal("1.20"),
                )
            )
    cpx = px
    for d in extra_sessions:
        cpx = max(1.0, cpx * 0.85)
        bar = PriceBar(
            security_id=sec_idx,
            bar_date=d,
            open=Decimal(str(round(cpx, 2))),
            high=Decimal(str(round(cpx * 1.01, 2))),
            low=Decimal(str(round(cpx * 0.95, 2))),
            close=Decimal(str(round(cpx, 2))),
            volume=9_000_000,
        )
        bars.append(bar)
        bar_by_date[d] = bar
    return bars, bar_by_date, tech_features


def test_ablation_repeatability_zero_lookahead_and_config_hash_stability():
    as_of = date(2025, 11, 14)
    ds1 = _build_synthetic_ablation_dataset(as_of_date=as_of, extra_crash=False)
    ds2 = _build_synthetic_ablation_dataset(as_of_date=as_of, extra_crash=True)
    cfg = BacktestStrategyConfig(
        account_size_eur=Decimal("10000.00"),
        risk_percentage=Decimal("0.015"),
        fx_eur_per_usd=Decimal("0.91"),
        tp1_policy="r_multiple",
        tp1_r_multiple=Decimal("1.5"),
        tp2_r_multiple=Decimal("2.5"),
        max_portfolio_heat_pct=Decimal("0.04"),
        max_positions_per_sector=1,
        max_open_positions=3,
        phase1_max_drawdown_cap_eur=Decimal("1000.00"),
        critic_soft_penalty_score_max=8,
        critic_soft_penalty_amount=Decimal("0.05"),
    )

    rep1 = run_312_ablation(ds1, cfg)
    rep1_repeat = run_312_ablation(ds1, cfg)
    rep2 = run_312_ablation(ds2, cfg)

    assert rep1.model_dump() == rep1_repeat.model_dump()
    assert rep1.model_dump() == rep2.model_dump()
    assert rep1.baseline.metrics.total_trades > 0
    assert rep1.cross_sectional_rs_with_haircut.haircutted_trades > 0

    for arm in rep1.arms:
        assert arm.metrics.exceeded_drawdown_cap == (
            arm.metrics.max_drawdown_eur > arm.metrics.phase1_drawdown_cap_eur
        )

    assert compute_strategy_config_hash(BacktestStrategyConfig()) == compute_strategy_config_hash(
        BacktestStrategyConfig(critic_haircut_ablation_mode="off", critic_soft_penalty_score_max=11)
    )
    assert compute_strategy_config_hash(BacktestStrategyConfig()) != compute_strategy_config_hash(
        BacktestStrategyConfig(critic_haircut_ablation_mode="soft_penalty_by_score")
    )


def test_build_order_plan_whole_share_floor_brackets_and_split_tp2():
    for penalty, expected_mult, expected_qtys in (
        (0.05, Decimal("0.7500"), {1: 0, 2: 1, 3: 2, 4: 3}),
        (0.10, Decimal("0.5000"), {1: 0, 2: 1, 3: 1, 4: 2}),
    ):
        for base_qty, exp_qty in expected_qtys.items():
            sig = parse_forseti_payload(
                _sample_signal_payload(
                    shares=base_qty,
                    position_size_eur=float(base_qty * 100),
                    critic_effect={
                        "status": "completed",
                        "verdict": "accept",
                        "applied_confidence_penalty": penalty,
                        "decision_changed": False,
                        "proposed_decision": "trade",
                    },
                )
            )[0]
            plan = build_order_plan(sig, apply_critic_haircut=True)
            if exp_qty == 0:
                assert not isinstance(plan, BracketOrderPlan)
                assert plan.reason == "critic_haircut_below_min_size"
            else:
                assert isinstance(plan, BracketOrderPlan)
                assert plan.qty == exp_qty
                assert plan.critic_haircut_multiplier == expected_mult
                assert plan.stop_loss_price < plan.limit_price < plan.take_profit_price
                expected_eur = (
                    Decimal(str(base_qty * 100)) * Decimal(exp_qty) / Decimal(base_qty)
                ).quantize(Decimal("0.01"))
                assert plan.position_size_eur == expected_eur

    sig4 = parse_forseti_payload(
        _sample_signal_payload(
            shares=4,
            position_size_eur=400.0,
            critic_effect={"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0.05},
        )
    )[0]
    split = build_order_plans(sig4, split_tp2=True, apply_critic_haircut=True)
    assert isinstance(split, list)
    assert sum(p.qty for p in split) == 3


@pytest.mark.parametrize("bad_penalty", ["NaN", "Infinity", "-Infinity", "not-a-number", True])
def test_regression_parse_critic_summary_preserves_block_on_nonfinite_or_invalid_penalty(bad_penalty: Any):
    """Non-finite/invalid applied_confidence_penalty in JSON must block auto-execution, not coerce to 0."""
    signal = parse_forseti_payload(
        _sample_signal_payload(
            critic_effect={
                "status": "completed",
                "verdict": "accept",
                "applied_confidence_penalty": bad_penalty,
                "decision_changed": False,
                "proposed_decision": "trade",
            }
        )
    )[0]
    assert signal.critic_effect is not None
    assert signal.critic_effect.blocks_auto_execute is True
    assert compute_critic_haircut_multiplier(signal.critic_effect, enabled=True) == Decimal("1.0000")

    broker = _StubBroker()
    report = execute_signals(
        [signal],
        broker=broker,
        execute=True,
        require_clean_critic=True,
        risk_config=PortfolioRiskConfig(enable_312_haircut=True),
    )
    assert report.results[0].outcome == "skipped"
    assert broker.submitted == []


@pytest.mark.parametrize(
    "hard_critic_effect",
    [
        {"status": "completed", "verdict": "reject", "applied_confidence_penalty": 0.0},
        {"status": "completed", "verdict": "downgrade", "applied_confidence_penalty": 0.0},
        {"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0.0, "decision_changed": True},
        {"status": "completed", "verdict": "accept", "applied_confidence_penalty": 0.0, "proposed_decision": "no_trade"},
        {
            "status": "completed",
            "verdict": "accept",
            "applied_confidence_penalty": 0.0,
            "reason_codes": [" Violated_Hard_Rule "],
        },
        {
            "status": "completed",
            "verdict": "accept",
            "applied_confidence_penalty": 0.0,
            "reason_codes": ["stale_or_incomplete_data"],
        },
        {
            "status": "completed",
            "verdict": "accept",
            "applied_confidence_penalty": 0.0,
            "objection_counts": {"violated_hard_rule": 1},
        },
        {
            "status": "completed",
            "verdict": "accept",
            "applied_confidence_penalty": 0.0,
            "objection_counts": {"stale_or_incomplete_data": 1},
        },
    ],
)
def test_regression_hard_critic_blocks_remain_enforced_even_with_allow_critic_penalty(
    hard_critic_effect: dict[str, Any],
):
    """require_clean_critic=False (--allow-critic-penalty) must NEVER bypass hard safety/rule blocks."""
    signal = parse_forseti_payload(_sample_signal_payload(critic_effect=hard_critic_effect))[0]
    broker = _StubBroker()
    report = execute_signals(
        [signal],
        broker=broker,
        execute=True,
        require_clean_critic=False,
        risk_config=PortfolioRiskConfig(enable_312_haircut=True),
    )
    assert report.results[0].outcome in {"skipped", "rejected"}
    assert broker.submitted == []


@pytest.mark.parametrize("unrecognized_verdict", ["unknown", "fail", "block", "hold", "caution"])
def test_regression_unrecognized_critic_verdict_fails_closed(unrecognized_verdict: str):
    """Non-empty unrecognized Critic verdicts must block auto-execution even when penalty is 0."""
    summary = CriticSummary(
        status="completed",
        verdict=unrecognized_verdict,
        applied_confidence_penalty=Decimal("0"),
    )
    assert summary.blocks_auto_execute is True
    assert summary.is_soft_penalty is False


def test_regression_redact_public_text_scrubs_underscore_prefixed_tokens_and_keys():
    """redact_public_text must scrub Bearer tokens and Alpaca keys even after underscore prefixes."""
    fake_tok = "example-bearer-val"
    fake_bearer = "Bearer " + fake_tok
    fake_key = "PK" + "ABCDEFGHIJKLMNOP12"
    raw = f"reason_{fake_bearer} and id_{fake_key}"
    scrubbed = redact_public_text(raw)
    assert fake_tok not in scrubbed
    assert fake_key not in scrubbed

    now = datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc)
    cid = f"forseti-nvda-{fake_key}-1234567890123"
    closed_orders = [
        PaperOrder(
            order_id="ord-buy-1",
            client_order_id=cid,
            symbol="NVDA",
            side="buy",
            order_type="limit",
            qty="3",
            status="filled",
            time_in_force="gtc",
            limit_price="100.00",
            created_at=now - timedelta(days=5),
            filled_at=now - timedelta(days=4),
            filled_qty=Decimal("3"),
            filled_avg_price=Decimal("100.00"),
            legs=(
                PaperOrder(
                    order_id="ord-tp-1",
                    client_order_id="tp-cid",
                    symbol="NVDA",
                    side="sell",
                    order_type="limit",
                    qty="3",
                    status="filled",
                    time_in_force="gtc",
                    limit_price="120.00",
                    filled_at=now - timedelta(days=1),
                    filled_qty=Decimal("3"),
                    filled_avg_price=Decimal("120.00"),
                ),
            ),
        )
    ]
    attr = build_realized_attribution(
        closed_orders=closed_orders,
        fill_activities=[],
        open_positions=[],
        open_orders=[],
        snapshots=[
            {
                "client_order_id": cid,
                "broker_order_id": "ord-buy-1",
                "critic_verdict": "accept",
                "critic_penalty": "0.0500",
                "critic_haircut_multiplier": "0.7500",
                "order_plan": {
                    "limit_price": "100.00",
                    "stop_loss_price": "90.00",
                    "take_profit_price": "120.00",
                    "critic_cohort": "clean",
                },
            }
        ],
        trading_date_et=date(2026, 12, 10),
    )
    report = DetailedAutoRunReport(
        ran_at=now.isoformat(),
        mode="execute",
        require_clean_critic=True,
        trading_date_et="2026-12-10",
        execution_report=ExecutionReport(
            mode="execute",
            broker_checked=True,
            results=(
                ExecutionItemResult(
                    ticker="NVDA",
                    outcome="skipped",
                    reason=f"reason_{fake_bearer}",
                    detail=f"id_{fake_key}",
                ),
            ),
        ),
        attribution=attr,
    )
    md = render_auto_markdown(report)
    assert fake_tok not in md
    assert fake_key not in md


def test_regression_cross_sectional_rs_slot_ranking_does_not_invert_on_missing_score():
    """Under cross_sectional_rs, a missing ranking_score (None) must not outrank [0, 1] scores via rr*conf."""
    plan_a = BracketOrderPlan(
        "AAA",
        5,
        Decimal("100"),
        Decimal("90"),
        Decimal("120"),
        "gtc",
        "cid-a",
        (Decimal("98"), Decimal("100")),
    )
    plan_b = BracketOrderPlan(
        "BBB",
        5,
        Decimal("100"),
        Decimal("90"),
        Decimal("130"),
        "gtc",
        "cid-b",
        (Decimal("98"), Decimal("100")),
    )
    sig_ranked = TradeSignal(
        "AAA",
        "trade",
        risk_reward=Decimal("2.0"),
        confidence=Decimal("0.75"),
        ranking_score=Decimal("0.92"),
    )
    sig_missing = TradeSignal(
        "BBB",
        "trade",
        risk_reward=Decimal("3.0"),
        confidence=Decimal("0.85"),
        ranking_score=None,
    )

    score_a = compute_candidate_ranking_score(sig_ranked, plan_a, "cross_sectional_rs")
    score_b = compute_candidate_ranking_score(sig_missing, plan_b, "cross_sectional_rs")
    ranked = rank_trade_candidates(
        [
            SlotCandidate(0, sig_missing, plan_b, "defence", score_b),
            SlotCandidate(1, sig_ranked, plan_a, "ai", score_a),
        ],
        "cross_sectional_rs",
    )
    assert [c.plan.symbol for c in ranked] == ["AAA", "BBB"]
