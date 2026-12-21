"""Black-box acceptance tests for Issue #329: Narrower-scope sector diversification."""
from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal

from sqlmodel import Session, select

from app.db.models import (
    EarningsEvent,
    Fundamental,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
    TechnicalFeature,
)
from app.ingestion.universe import UNIVERSE, seed_universe
from app.rag.ingestion.news import SectorNewsIngestor
from app.services.screening import run_screening
from scripts.paper_trading.models import (
    BracketOrderPlan,
    PaperAccount,
    PaperOrder,
    PaperPosition,
    PortfolioRiskConfig,
    SubmittedOrder,
    TradeSignal,
)
from scripts.paper_trading.runner import execute_signals

_PRE_EXISTING_43: tuple[tuple[str, str, str, str], ...] = (
    ("NVDA", "NVIDIA Corporation", "NASDAQ", "ai"),
    ("MSFT", "Microsoft Corporation", "NASDAQ", "ai"),
    ("GOOGL", "Alphabet Inc. (Class A)", "NASDAQ", "ai"),
    ("AMD", "Advanced Micro Devices, Inc.", "NASDAQ", "ai"),
    ("PLTR", "Palantir Technologies Inc.", "NASDAQ", "ai"),
    ("LMT", "Lockheed Martin Corporation", "NYSE", "defence"),
    ("RTX", "RTX Corporation", "NYSE", "defence"),
    ("NOC", "Northrop Grumman Corporation", "NYSE", "defence"),
    ("GD", "General Dynamics Corporation", "NYSE", "defence"),
    ("KTOS", "Kratos Defense & Security Solutions, Inc.", "NASDAQ", "defence"),
    ("CEG", "Constellation Energy Corporation", "NASDAQ", "nuclear"),
    ("VST", "Vistra Corp.", "NYSE", "nuclear"),
    ("SMR", "NuScale Power Corporation", "NYSE", "nuclear"),
    ("OKLO", "Oklo Inc.", "NYSE", "nuclear"),
    ("BWXT", "BWX Technologies, Inc.", "NYSE", "nuclear"),
    ("NEE", "NextEra Energy, Inc.", "NYSE", "green_energy"),
    ("ENPH", "Enphase Energy, Inc.", "NASDAQ", "green_energy"),
    ("FSLR", "First Solar, Inc.", "NASDAQ", "green_energy"),
    ("BE", "Bloom Energy Corporation", "NYSE", "green_energy"),
    ("PLUG", "Plug Power Inc.", "NASDAQ", "green_energy"),
    ("IBM", "International Business Machines Corporation", "NYSE", "quantum"),
    ("IONQ", "IonQ, Inc.", "NYSE", "quantum"),
    ("RGTI", "Rigetti Computing, Inc.", "NASDAQ", "quantum"),
    ("QBTS", "D-Wave Quantum Inc.", "NYSE", "quantum"),
    ("QUBT", "Quantum Computing Inc.", "NASDAQ", "quantum"),
    ("ISRG", "Intuitive Surgical, Inc.", "NASDAQ", "robotics"),
    ("TER", "Teradyne, Inc.", "NASDAQ", "robotics"),
    ("ZBRA", "Zebra Technologies Corporation", "NASDAQ", "robotics"),
    ("SYM", "Symbotic Inc.", "NASDAQ", "robotics"),
    ("SERV", "Serve Robotics Inc.", "NASDAQ", "robotics"),
    ("RKLB", "Rocket Lab USA, Inc.", "NASDAQ", "space"),
    ("LUNR", "Intuitive Machines, Inc.", "NASDAQ", "space"),
    ("ASTS", "AST SpaceMobile, Inc.", "NASDAQ", "space"),
    ("SPCE", "Virgin Galactic Holdings, Inc.", "NYSE", "space"),
    ("PL", "Planet Labs PBC", "NYSE", "space"),
    ("CRWV", "CoreWeave, Inc.", "NASDAQ", "neocloud"),
    ("NBIS", "Nebius Group N.V.", "NASDAQ", "neocloud"),
    ("WYFI", "WhiteFiber, Inc.", "NASDAQ", "neocloud"),
    ("IREN", "IREN Limited", "NASDAQ", "neocloud"),
    ("APLD", "Applied Digital Corporation", "NASDAQ", "neocloud"),
    ("CORZ", "Core Scientific, Inc.", "NASDAQ", "neocloud"),
    ("WULF", "TeraWulf Inc.", "NASDAQ", "neocloud"),
    ("CIFR", "Cipher Digital Inc.", "NASDAQ", "neocloud"),
)

_EXPECTED_NEW_SECTORS: dict[str, set[str]] = {
    "healthcare": {"LLY", "UNH", "ABBV", "TMO", "VRTX"},
    "financials": {"JPM", "V", "GS", "BLK", "PGR"},
    "industrials": {"CAT", "HON", "DE", "UNP", "URI"},
    "energy": {"XOM", "CVX", "COP", "EOG", "MPC"},
    "consumer_staples": {"COST", "PG", "KO", "PEP", "CL"},
}

_SELLOFF_THEMATIC_SECTORS: frozenset[str] = frozenset(
    {"neocloud", "space", "quantum", "nuclear", "green_energy"}
)


class _DryRunPaperBroker:
    def __init__(self, *, equity: str = "100000.00") -> None:
        bal = Decimal(equity)
        self.account = PaperAccount(
            account_number="PA3ISSUE329",
            status="ACTIVE",
            currency="USD",
            buying_power=bal,
            cash=bal,
            equity=bal,
            portfolio_value=bal,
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


def test_universe_diversification_preserves_43_and_adds_25_non_thematic_equities():
    assert len(UNIVERSE) == 68
    tickers = [entry.ticker for entry in UNIVERSE]
    assert len(set(tickers)) == 68
    assert all(entry.exchange in {"NASDAQ", "NYSE"} for entry in UNIVERSE)

    tag_values = [tag.value for tag in SectorTag]
    assert len(tag_values) == 13
    assert all(len(tag) <= 32 for tag in tag_values)
    assert {entry.sector_tag.value for entry in UNIVERSE} == set(tag_values)

    actual_by_ticker = {
        entry.ticker: (entry.ticker, entry.name, entry.exchange, entry.sector_tag.value)
        for entry in UNIVERSE
    }
    for existing in _PRE_EXISTING_43:
        assert actual_by_ticker[existing[0]] == existing

    for sector, expected_tickers in _EXPECTED_NEW_SECTORS.items():
        actual_sector_tickers = {
            entry.ticker for entry in UNIVERSE if entry.sector_tag.value == sector
        }
        assert actual_sector_tickers == expected_tickers


def _build_security_bars(security_id: int, as_of: date, *, selloff: bool) -> list[PriceBar]:
    start_date = as_of - timedelta(days=204)
    bars: list[PriceBar] = []
    for idx in range(205):
        bar_date = start_date + timedelta(days=idx)
        if selloff:
            close = Decimal("80.00") if idx == 204 else Decimal("120.00")
        else:
            close = Decimal("100.00") + (Decimal("0.20") * Decimal(idx))
        bars.append(
            PriceBar(
                security_id=security_id,
                bar_date=bar_date,
                open=close - Decimal("0.20"),
                high=close + Decimal("0.80"),
                low=close - Decimal("0.80"),
                close=close,
                volume=2_000_000,
            )
        )
    return bars


def _feature_for_regime(security_id: int, as_of: date, *, regime: str) -> TechnicalFeature:
    if regime == "selloff":
        return TechnicalFeature(
            security_id=security_id,
            as_of_date=as_of,
            rsi_14=Decimal("40.00"),
            sma_50=Decimal("110.00"),
            sma_200=Decimal("120.00"),
            volume_trend=Decimal("0.90"),
        )
    if regime == "watchlist":
        return TechnicalFeature(
            security_id=security_id,
            as_of_date=as_of,
            rsi_14=Decimal("55.00"),
            sma_50=Decimal("145.00"),
            sma_200=Decimal("120.00"),
            volume_trend=Decimal("1.10"),
        )
    return TechnicalFeature(
        security_id=security_id,
        as_of_date=as_of,
        rsi_14=Decimal("55.00"),
        sma_50=Decimal("135.00"),
        sma_200=Decimal("120.00"),
        volume_trend=Decimal("1.25"),
    )


def test_simulated_thematic_selloff_resilience_with_run_screening(db_engine):
    as_of = date(2026, 9, 8)
    seed_universe(engine=db_engine)

    with Session(db_engine) as session:
        securities = session.exec(select(Security)).all()
        assert len(securities) == 68
        sector_by_ticker = {sec.ticker: SectorTag(sec.sector_tag).value for sec in securities}

        session.add(MacroDaily(obs_date=as_of, vix=Decimal("18.00"), eur_usd=Decimal("1.1000")))
        for sec in securities:
            assert sec.id is not None
            sector = sector_by_ticker[sec.ticker]
            if sector in _SELLOFF_THEMATIC_SECTORS:
                regime = "selloff"
            elif sector in _EXPECTED_NEW_SECTORS:
                regime = "uptrend"
            else:
                regime = "watchlist"

            session.add_all(_build_security_bars(sec.id, as_of, selloff=(regime == "selloff")))
            session.add(_feature_for_regime(sec.id, as_of, regime=regime))
            session.add(
                Fundamental(
                    security_id=sec.id,
                    as_of_date=as_of - timedelta(days=10),
                    revenue_growth=Decimal("0.30"),
                    fcf=Decimal("5000000000"),
                    debt_to_equity=Decimal("0.30"),
                    eps_trend=Decimal("0.20"),
                    margins=Decimal("0.28"),
                    raw_payload={},
                )
            )
            session.add(
                EarningsEvent(
                    security_id=sec.id,
                    report_date=as_of + timedelta(days=30),
                    confirmed=True,
                )
            )
        session.commit()

    screening = run_screening(engine=db_engine, today=as_of, verbose=True)

    assert screening.universe_size == 68
    assert screening.analyzed_count == 68
    assert screening.failed_count == 0

    hard_veto_items = [
        item for item in screening.items if item.diagnosis is not None and item.diagnosis.stage == "hard_veto"
    ]
    assert len(hard_veto_items) == 28
    assert len(hard_veto_items) / screening.universe_size < 0.60

    trade_items = [item for item in screening.items if item.decision == "trade"]
    assert screening.trade_count == 25
    trade_sectors = {sector_by_ticker[item.ticker] for item in trade_items}
    assert len(trade_sectors) >= 3
    assert trade_sectors == set(_EXPECTED_NEW_SECTORS)


def _trade_signal(ticker: str, sector_tag: str, confidence: str) -> TradeSignal:
    return TradeSignal(
        ticker=ticker,
        decision="trade",
        sector_tag=sector_tag,
        entry_range=(Decimal("98.00"), Decimal("100.00")),
        stop_loss=Decimal("95.00"),
        take_profit=(Decimal("110.00"), Decimal("115.00")),
        risk_reward=Decimal("2.0"),
        position_size_eur=Decimal("9000.00"),
        shares=100,
        fx_usd_per_eur=Decimal("1.10"),
        confidence=Decimal(confidence),
        trace_id=f"trace-{ticker.lower()}",
    )


def test_portfolio_sector_caps_admit_six_slots_across_diversified_sectors():
    config = PortfolioRiskConfig(
        max_portfolio_heat_pct=Decimal("0.10"),
        max_positions_per_sector=2,
        max_open_positions=6,
        slot_ranking="confidence_desc",
        drawdown_throttle_pct=None,
    )
    diversified_candidates = [
        ("LLY", "healthcare", "0.95"),
        ("UNH", "healthcare", "0.94"),
        ("JPM", "financials", "0.93"),
        ("V", "financials", "0.92"),
        ("CAT", "industrials", "0.91"),
        ("HON", "industrials", "0.90"),
        ("XOM", "energy", "0.89"),
        ("CVX", "energy", "0.88"),
        ("COST", "consumer_staples", "0.87"),
        ("PG", "consumer_staples", "0.86"),
    ]
    signals = [_trade_signal(ticker, sector, conf) for ticker, sector, conf in diversified_candidates]
    sector_map = {ticker: sector for ticker, sector, _ in diversified_candidates}

    report = execute_signals(
        signals,
        broker=_DryRunPaperBroker(equity="100000.00"),
        execute=False,
        risk_config=config,
        sector_by_ticker=sector_map,
    )

    admitted = [res for res in report.results if res.outcome == "dry_run"]
    skipped = [res for res in report.results if res.outcome == "skipped"]
    assert len(admitted) == 6
    assert len({sector_map[res.ticker] for res in admitted}) >= 3
    assert all(res.reason == "max_open_positions_reached" for res in skipped)

    thematic_only = [_trade_signal(f"AI{idx}", "ai", f"0.9{5 - idx}") for idx in range(6)]
    thematic_report = execute_signals(
        thematic_only,
        broker=_DryRunPaperBroker(equity="100000.00"),
        execute=False,
        risk_config=config,
        sector_by_ticker={sig.ticker: "ai" for sig in thematic_only},
    )
    thematic_admitted = [res for res in thematic_report.results if res.outcome == "dry_run"]
    thematic_skipped = [res for res in thematic_report.results if res.outcome == "skipped"]
    assert len(thematic_admitted) == 2
    assert all(res.reason == "sector_cap_reached" for res in thematic_skipped)


def test_sector_news_ingestor_covers_all_13_sector_tags():
    expected_tags = {tag.value for tag in SectorTag}
    assert len(expected_tags) == 13
    assert set(SectorNewsIngestor.SECTOR_PROXY_TICKERS.keys()) == expected_tags

    universe_sector_by_ticker = {entry.ticker: entry.sector_tag.value for entry in UNIVERSE}
    for sector, proxy_ticker in SectorNewsIngestor.SECTOR_PROXY_TICKERS.items():
        assert universe_sector_by_ticker.get(proxy_ticker) == sector
