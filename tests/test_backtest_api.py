"""Integration and auth tests for /backtests/* FastAPI endpoints."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import socket

from fastapi.testclient import TestClient
import pytest
from sqlmodel import Session

from app.api.backtests import get_backtest_engine, get_backtest_settings
from app.db.backtest_repository import (
    count_trade_backtest_snapshots,
    get_backtest_run,
    list_trade_backtest_snapshots,
)
from app.db.models import (
    Fundamental,
    MacroDaily,
    PriceBar,
    SectorTag,
    Security,
)
from app.db.repository import upsert_macro_daily_rows, upsert_price_bars
from app.ingestion.universe import SURVIVORSHIP_CAVEAT
from app.main import app, get_analysis_engine
from app.schemas.backtest import (
    BacktestRunResponse,
    TradeBacktestSnapshotListResponse,
    TradeBacktestSnapshotResponse,
)
from app.settings import Settings


def _weekday_dates(start: date, count: int) -> list[date]:
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def _seed_market_history(db_engine) -> tuple[date, date]:
    with Session(db_engine) as session:
        nvda = Security(
            ticker="NVDA",
            name="NVIDIA Corporation",
            exchange="NASDAQ",
            sector_tag=SectorTag.ai,
        )
        asml = Security(
            ticker="ASML",
            name="ASML Holding",
            exchange="NASDAQ",
            sector_tag=SectorTag.ai,
        )
        session.add(nvda)
        session.add(asml)
        session.commit()
        session.refresh(nvda)
        session.refresh(asml)

        assert nvda.id is not None
        assert asml.id is not None

        trading_days = _weekday_dates(date(2025, 1, 2), 260)
        bars: list[PriceBar] = []
        for idx, bar_date in enumerate(trading_days):
            nvda_close = Decimal("100.00") + Decimal("0.20") * Decimal(idx)
            asml_close = Decimal("200.00") + Decimal("0.15") * Decimal(idx)
            bars.append(
                PriceBar(
                    security_id=nvda.id,
                    bar_date=bar_date,
                    open=nvda_close - Decimal("0.50"),
                    high=nvda_close + Decimal("1.00"),
                    low=nvda_close - Decimal("1.00"),
                    close=nvda_close,
                    volume=2_500_000,
                )
            )
            bars.append(
                PriceBar(
                    security_id=asml.id,
                    bar_date=bar_date,
                    open=asml_close - Decimal("0.50"),
                    high=asml_close + Decimal("1.00"),
                    low=asml_close - Decimal("1.00"),
                    close=asml_close,
                    volume=1_500_000,
                )
            )

        session.add(
            Fundamental(
                security_id=nvda.id,
                as_of_date=date(2025, 1, 2),
                revenue_growth=Decimal("0.30"),
                fcf=Decimal("5000000000.00"),
                debt_to_equity=Decimal("0.35"),
                eps_trend=Decimal("0.20"),
                margins=Decimal("0.28"),
                raw_payload={},
            )
        )
        session.add(
            Fundamental(
                security_id=asml.id,
                as_of_date=date(2025, 1, 2),
                revenue_growth=Decimal("0.22"),
                fcf=Decimal("3000000000.00"),
                debt_to_equity=Decimal("0.40"),
                eps_trend=Decimal("0.12"),
                margins=Decimal("0.25"),
                raw_payload={},
            )
        )
        session.commit()

    upsert_price_bars(bars, engine=db_engine)
    upsert_macro_daily_rows(
        [
            MacroDaily(obs_date=day, vix=Decimal("16.50"))
            for day in trading_days[::5]
        ],
        engine=db_engine,
    )
    return trading_days[-60], trading_days[-1]


@pytest.fixture
def backtest_client(db_engine):
    local_settings = Settings(_env_file=None, APP_ENV="local", BACKTEST_REQUIRE_AUTH=False)
    app.dependency_overrides[get_backtest_engine] = lambda: db_engine
    app.dependency_overrides[get_analysis_engine] = lambda: db_engine
    app.dependency_overrides[get_backtest_settings] = lambda: local_settings
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


class TestBacktestRunEndpoint:
    def test_post_backtest_run_single_ticker_and_cache_hit(self, backtest_client, db_engine, monkeypatch):
        start_date, as_of_date = _seed_market_history(db_engine)

        def fail_socket(*_args, **_kwargs):
            raise AssertionError("Backtest API must not open network sockets")

        monkeypatch.setattr(socket, "create_connection", fail_socket)

        payload = {
            "mode": "single_ticker",
            "ticker": "nvda",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
            "use_cache": True,
        }
        first = backtest_client.post("/backtests/run", json=payload)
        assert first.status_code == 200
        first_body = BacktestRunResponse(**first.json())
        assert first_body.mode == "single_ticker"
        assert first_body.ticker == "NVDA"
        assert first_body.scope_key == "TICKER:NVDA"
        assert first_body.cache_hit is False
        assert first_body.survivorship_caveat == SURVIVORSHIP_CAVEAT

        second = backtest_client.post("/backtests/run", json=payload)
        assert second.status_code == 200
        second_body = BacktestRunResponse(**second.json())
        assert second_body.cache_hit is True
        assert second_body.run_id == first_body.run_id
        assert second_body.strategy_config_hash == first_body.strategy_config_hash

    def test_post_backtest_run_portfolio_mode(self, backtest_client, db_engine):
        start_date, as_of_date = _seed_market_history(db_engine)

        response = backtest_client.post(
            "/backtests/run",
            json={
                "mode": "portfolio",
                "start_date": start_date.isoformat(),
                "as_of_date": as_of_date.isoformat(),
            },
        )
        assert response.status_code == 200
        body = BacktestRunResponse(**response.json())
        assert body.mode == "portfolio"
        assert body.scope_key == "PORTFOLIO"
        assert body.ticker is None
        assert body.metrics.sessions_evaluated > 0

    def test_post_backtest_run_unknown_ticker_returns_404(self, backtest_client, db_engine):
        _seed_market_history(db_engine)

        response = backtest_client.post(
            "/backtests/run",
            json={"mode": "single_ticker", "ticker": "NOPE"},
        )
        assert response.status_code == 404
        assert response.json()["detail"] == "ticker_not_found: NOPE"

    def test_post_backtest_run_invalid_dates_returns_422(self, backtest_client):
        response = backtest_client.post(
            "/backtests/run",
            json={
                "mode": "portfolio",
                "start_date": "2026-02-01",
                "as_of_date": "2026-01-01",
            },
        )
        assert response.status_code == 422

    def test_backtest_router_honors_get_analysis_engine_override(self, db_engine):
        start_date, as_of_date = _seed_market_history(db_engine)
        local_settings = Settings(_env_file=None, APP_ENV="local", BACKTEST_REQUIRE_AUTH=False)
        app.dependency_overrides[get_analysis_engine] = lambda: db_engine
        app.dependency_overrides[get_backtest_settings] = lambda: local_settings
        try:
            response = TestClient(app).post(
                "/backtests/run",
                json={
                    "mode": "single_ticker",
                    "ticker": "NVDA",
                    "start_date": start_date.isoformat(),
                    "as_of_date": as_of_date.isoformat(),
                },
            )
        finally:
            app.dependency_overrides.clear()

        assert response.status_code == 200


class TestTradeBacktestSnapshotsEndpoints:
    def test_create_snapshot_paper_and_live_and_idempotent_replay(self, backtest_client, db_engine):
        start_date, as_of_date = _seed_market_history(db_engine)

        paper_payload = {
            "client_order_id": "forseti-nvda-20260101-paper-1",
            "account_mode": "paper",
            "ticker": "nvda",
            "broker_order_id": "broker-order-001",
            "trace_id": "0123456789abcdef0123456789abcdef",
            "agent_run_id": "agent-run-uuid-001",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
            "order_plan": {
                "ticker": "NVDA",
                "qty": 5,
                "limit_price": "150.25",
                "stop_loss": "142.00",
            },
            "submitted_at": "2026-01-15T14:30:00Z",
        }
        first_resp = backtest_client.post("/backtests/trade-snapshots", json=paper_payload)
        assert first_resp.status_code == 200
        first_snapshot = TradeBacktestSnapshotResponse(**first_resp.json())
        assert first_snapshot.account_mode == "paper"
        assert first_snapshot.ticker == "NVDA"
        assert first_snapshot.as_of_date == as_of_date
        assert first_snapshot.survivorship_caveat == SURVIVORSHIP_CAVEAT
        assert first_snapshot.symbol_summary["strategy_config_hash"] == first_snapshot.strategy_config_hash
        assert first_snapshot.portfolio_summary["engine_version"] == first_snapshot.engine_version

        symbol_run = get_backtest_run(first_snapshot.symbol_backtest_run_id, engine=db_engine)
        portfolio_run = get_backtest_run(first_snapshot.portfolio_backtest_run_id, engine=db_engine)
        assert symbol_run is not None and symbol_run.mode == "single_ticker"
        assert portfolio_run is not None and portfolio_run.mode == "portfolio"

        replay_payload = {**paper_payload, "broker_order_id": "broker-order-001-replayed"}
        replay_resp = backtest_client.post("/backtests/trade-snapshots", json=replay_payload)
        assert replay_resp.status_code == 200
        replay_snapshot = TradeBacktestSnapshotResponse(**replay_resp.json())
        assert replay_snapshot.id == first_snapshot.id
        assert replay_snapshot.broker_order_id == "broker-order-001-replayed"
        assert count_trade_backtest_snapshots(
            client_order_id="forseti-nvda-20260101-paper-1",
            engine=db_engine,
        ) == 1

        live_payload = {
            "client_order_id": "forseti-asml-20260101-live-1",
            "account_mode": "live",
            "ticker": "ASML",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
            "order_plan": {"ticker": "ASML", "qty": 2},
        }
        live_resp = backtest_client.post("/backtests/trade-snapshots", json=live_payload)
        assert live_resp.status_code == 200
        live_snapshot = TradeBacktestSnapshotResponse(**live_resp.json())
        assert live_snapshot.account_mode == "live"
        assert live_snapshot.ticker == "ASML"

    def test_create_snapshot_defaults_as_of_date_to_today_utc(self, backtest_client, db_engine):
        _seed_market_history(db_engine)
        expected_today = datetime.now(timezone.utc).date()

        resp = backtest_client.post(
            "/backtests/trade-snapshots",
            json={
                "client_order_id": "forseti-nvda-default-date",
                "account_mode": "paper",
                "ticker": "NVDA",
                "order_plan": {"ticker": "NVDA", "qty": 1},
            },
        )
        assert resp.status_code == 200
        snapshot = TradeBacktestSnapshotResponse(**resp.json())
        assert snapshot.as_of_date == expected_today

    def test_create_snapshot_unknown_ticker_returns_404(self, backtest_client, db_engine):
        _seed_market_history(db_engine)

        resp = backtest_client.post(
            "/backtests/trade-snapshots",
            json={
                "client_order_id": "forseti-nope-1",
                "account_mode": "paper",
                "ticker": "NOPE",
            },
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "ticker_not_found: NOPE"

    def test_create_snapshot_redacts_secrets_accounts_and_urls(self, backtest_client, db_engine):
        start_date, as_of_date = _seed_market_history(db_engine)

        resp = backtest_client.post(
            "/backtests/trade-snapshots",
            json={
                "client_order_id": "forseti-nvda-redact-1",
                "account_mode": "paper",
                "ticker": "NVDA",
                "broker_order_id": "9b7f3e4a-1234-4567-8901-abcdef123456",
                "trace_id": "0123456789abcdef0123456789abcdef",
                "start_date": start_date.isoformat(),
                "as_of_date": as_of_date.isoformat(),
                "order_plan": {
                    "ticker": "NVDA",
                    "account_number": "PA3999111222",
                    "apca_api_key_id": "PK1234567890ABCDEF1234",
                    "apca_api_secret_key": "super-secret-value",
                    "authorization": "Bearer " + ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "payload", "sig"]),
                    "note": (
                        "Submitted via https://forseti-api-123456.europe-west4.run.app "
                        "by trader@example.com with Bearer secret_token_xyz "
                        "and key PK1234567890ABCDEF1234"
                    ),
                    "limit_price": "150.123456789",
                },
            },
        )
        assert resp.status_code == 200
        body = TradeBacktestSnapshotResponse(**resp.json())

        assert "account_number" not in body.order_plan
        assert "apca_api_key_id" not in body.order_plan
        assert "apca_api_secret_key" not in body.order_plan
        assert "authorization" not in body.order_plan
        assert "forseti-api-123456" not in body.order_plan["note"]
        assert "trader@example.com" not in body.order_plan["note"]
        assert "secret_token_xyz" not in body.order_plan["note"]
        assert "PK1234567890ABCDEF1234" not in body.order_plan["note"]
        assert body.order_plan["limit_price"] == "150.123456789"
        assert body.client_order_id == "forseti-nvda-redact-1"
        assert body.trace_id == "0123456789abcdef0123456789abcdef"

        stored = list_trade_backtest_snapshots(
            client_order_id="forseti-nvda-redact-1",
            engine=db_engine,
        )[0]
        assert "account_number" not in stored.order_plan
        assert "forseti-api-123456" not in str(stored.order_plan)

    def test_list_trade_snapshots_filtering_and_limit(self, backtest_client, db_engine):
        start_date, as_of_date = _seed_market_history(db_engine)
        requests = [
            {
                "client_order_id": "cid-nvda-paper-1",
                "account_mode": "paper",
                "ticker": "NVDA",
                "start_date": start_date.isoformat(),
                "as_of_date": as_of_date.isoformat(),
            },
            {
                "client_order_id": "cid-nvda-paper-2",
                "account_mode": "paper",
                "ticker": "NVDA",
                "start_date": start_date.isoformat(),
                "as_of_date": as_of_date.isoformat(),
            },
            {
                "client_order_id": "cid-asml-live-1",
                "account_mode": "live",
                "ticker": "ASML",
                "start_date": start_date.isoformat(),
                "as_of_date": as_of_date.isoformat(),
            },
        ]
        for payload in requests:
            resp = backtest_client.post("/backtests/trade-snapshots", json=payload)
            assert resp.status_code == 200

        all_nvda = backtest_client.get("/backtests/trade-snapshots", params={"ticker": "nvda", "limit": 1})
        assert all_nvda.status_code == 200
        nvda_body = TradeBacktestSnapshotListResponse(**all_nvda.json())
        assert nvda_body.total == 2
        assert len(nvda_body.items) == 1
        assert nvda_body.items[0].ticker == "NVDA"

        live_only = backtest_client.get("/backtests/trade-snapshots", params={"account_mode": "live"})
        assert live_only.status_code == 200
        live_body = TradeBacktestSnapshotListResponse(**live_only.json())
        assert live_body.total == 1
        assert [item.client_order_id for item in live_body.items] == ["cid-asml-live-1"]

        exact_cid = backtest_client.get(
            "/backtests/trade-snapshots",
            params={"client_order_id": "cid-nvda-paper-1"},
        )
        assert exact_cid.status_code == 200
        exact_body = TradeBacktestSnapshotListResponse(**exact_cid.json())
        assert exact_body.total == 1
        assert exact_body.items[0].client_order_id == "cid-nvda-paper-1"

        bad_limit = backtest_client.get("/backtests/trade-snapshots", params={"limit": 201})
        assert bad_limit.status_code == 422


class TestBacktestAuthEnforcement:
    @pytest.mark.parametrize(
        ("env_name", "require_auth"),
        [("local", True), ("cloud", False)],
    )
    def test_auth_required_rejects_missing_or_malformed_bearer_tokens(
        self,
        db_engine,
        env_name,
        require_auth,
    ):
        _seed_market_history(db_engine)
        auth_settings = Settings(
            _env_file=None,
            APP_ENV=env_name,
            BACKTEST_REQUIRE_AUTH=require_auth,
            DATABASE_URL="postgresql://cloud-db/forseti",
            GOOGLE_CLOUD_PROJECT="test-project",
            VERTEX_AI_PROJECT="test-project",
            RAG_FAIL_LOUD=True,
        )
        app.dependency_overrides[get_backtest_engine] = lambda: db_engine
        app.dependency_overrides[get_analysis_engine] = lambda: db_engine
        app.dependency_overrides[get_backtest_settings] = lambda: auth_settings
        try:
            client = TestClient(app)

            invalid_headers = [
                {},
                {"Authorization": ""},
                {"Authorization": "   "},
                {"Authorization": "Basic dXNlcjpwYXNz"},
                {"Authorization": "Bearer"},
                {"Authorization": "Bearer    "},
                {"Authorization": "Bearer token-one token-two"},
            ]
            for headers in invalid_headers:
                run_resp = client.post(
                    "/backtests/run",
                    json={"mode": "portfolio"},
                    headers=headers,
                )
                assert run_resp.status_code == 401
                assert run_resp.headers["www-authenticate"] == "Bearer"
                if "Authorization" in headers and headers["Authorization"].strip():
                    assert headers["Authorization"] not in run_resp.text

                snap_resp = client.post(
                    "/backtests/trade-snapshots",
                    json={
                        "client_order_id": "auth-check-cid",
                        "account_mode": "paper",
                        "ticker": "NVDA",
                    },
                    headers=headers,
                )
                assert snap_resp.status_code == 401
                assert snap_resp.headers["www-authenticate"] == "Bearer"

                list_resp = client.get("/backtests/trade-snapshots", headers=headers)
                assert list_resp.status_code == 401
                assert list_resp.headers["www-authenticate"] == "Bearer"

            # Non-backtest endpoints remain scoped out of require_backtest_auth.
            assert client.get("/livez").status_code == 200
            assert client.get("/universe").status_code == 200

            for valid_scheme in ("Bearer", "bearer", "BEARER"):
                ok_list = client.get(
                    "/backtests/trade-snapshots",
                    headers={"Authorization": f"{valid_scheme} valid-token-123"},
                )
                assert ok_list.status_code == 200
        finally:
            app.dependency_overrides.clear()

    def test_local_mode_allows_unauthenticated_and_honors_valid_bearer(self, backtest_client, db_engine):
        _seed_market_history(db_engine)

        assert backtest_client.get("/backtests/trade-snapshots").status_code == 200
        assert (
            backtest_client.get(
                "/backtests/trade-snapshots",
                headers={"Authorization": "bearer local-dev-token"},
            ).status_code
            == 200
        )
        malformed = backtest_client.get(
            "/backtests/trade-snapshots",
            headers={"Authorization": "Basic dXNlcjpwYXNz"},
        )
        assert malformed.status_code == 401
        assert malformed.headers["www-authenticate"] == "Bearer"

    def test_require_backtest_auth_validates_configured_token_and_verifier_hook(self, db_engine):
        from app.api.backtests import get_backtest_token_verifier

        _seed_market_history(db_engine)
        secured_settings = Settings(
            _env_file=None,
            APP_ENV="cloud",
            BACKTEST_REQUIRE_AUTH=True,
            BACKTEST_BEARER_TOKEN="expected-secret-token",
        )
        app.dependency_overrides[get_backtest_engine] = lambda: db_engine
        app.dependency_overrides[get_analysis_engine] = lambda: db_engine
        app.dependency_overrides[get_backtest_settings] = lambda: secured_settings
        try:
            client = TestClient(app)
            wrong = client.get(
                "/backtests/trade-snapshots",
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert wrong.status_code == 401
            assert wrong.headers["www-authenticate"] == "Bearer"

            ok = client.get(
                "/backtests/trade-snapshots",
                headers={"Authorization": "Bearer expected-secret-token"},
            )
            assert ok.status_code == 200

            # Verifier hook enforces custom OIDC/token validation even without static token.
            app.dependency_overrides[get_backtest_settings] = lambda: Settings(
                _env_file=None,
                APP_ENV="cloud",
                BACKTEST_REQUIRE_AUTH=True,
            )
            app.dependency_overrides[get_backtest_token_verifier] = lambda: (lambda tok: tok == "oidc-ok")
            rejected = client.get(
                "/backtests/trade-snapshots",
                headers={"Authorization": "Bearer oidc-bad"},
            )
            assert rejected.status_code == 401
            accepted = client.get(
                "/backtests/trade-snapshots",
                headers={"Authorization": "Bearer oidc-ok"},
            )
            assert accepted.status_code == 200
        finally:
            app.dependency_overrides.clear()


class TestBacktestErrorMapping:
    def test_run_backtest_maps_time_stop_and_database_errors_to_503(self, backtest_client, monkeypatch):
        from sqlalchemy.exc import OperationalError

        from app.services.time_stop import TimeStopCalculationError

        monkeypatch.setattr(
            "app.api.backtests.run_backtest_from_request",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeStopCalculationError("calendar exhausted")),
        )
        res_ts = backtest_client.post("/backtests/run", json={"mode": "portfolio"})
        assert res_ts.status_code == 503
        assert res_ts.json()["detail"] == "time_stop_calculation_failed"

        db_exc = OperationalError(
            "SELECT 1",
            {},
            Exception("postgresql://forseti:supersecret@10.1.2.3/forseti"),
        )
        monkeypatch.setattr(
            "app.api.backtests.run_backtest_from_request",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(db_exc),
        )
        res_db = backtest_client.post("/backtests/run", json={"mode": "portfolio"})
        assert res_db.status_code == 503
        assert res_db.json()["detail"] == "database_unavailable"
        assert "supersecret" not in res_db.text
        assert "10.1.2.3" not in res_db.text

    def test_trade_snapshots_map_time_stop_and_database_errors_to_503(self, backtest_client, db_engine, monkeypatch):
        from sqlalchemy.exc import OperationalError

        from app.services.time_stop import TimeStopCalculationError

        start_date, as_of_date = _seed_market_history(db_engine)
        payload = {
            "client_order_id": "forseti-nvda-err-1",
            "account_mode": "paper",
            "ticker": "NVDA",
            "start_date": start_date.isoformat(),
            "as_of_date": as_of_date.isoformat(),
        }
        db_exc = OperationalError(
            "SELECT 1",
            {},
            Exception("postgresql://forseti:supersecret@10.1.2.3/forseti"),
        )

        # TimeStopCalculationError during run_backtest -> 503
        monkeypatch.setattr(
            "app.api.backtests.run_backtest",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeStopCalculationError("calendar gap")),
        )
        res_ts = backtest_client.post("/backtests/trade-snapshots", json=payload)
        assert res_ts.status_code == 503
        assert res_ts.json()["detail"] == "time_stop_calculation_failed"

        # SQLAlchemyError during get_security -> 503
        monkeypatch.setattr(
            "app.api.backtests.get_security",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(db_exc),
        )
        res_sec_db = backtest_client.post("/backtests/trade-snapshots", json=payload)
        assert res_sec_db.status_code == 503
        assert res_sec_db.json()["detail"] == "database_unavailable"
        assert "supersecret" not in res_sec_db.text
        assert "10.1.2.3" not in res_sec_db.text

        # SQLAlchemyError during GET /backtests/trade-snapshots -> 503
        monkeypatch.setattr(
            "app.api.backtests.list_trade_backtest_snapshots",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(db_exc),
        )
        res_list_db = backtest_client.get("/backtests/trade-snapshots")
        assert res_list_db.status_code == 503
        assert res_list_db.json()["detail"] == "database_unavailable"
        assert "supersecret" not in res_list_db.text
        assert "10.1.2.3" not in res_list_db.text

    def test_trade_snapshot_defaults_align_with_live_settings_and_fx(self, db_engine):
        from app.api.backtests import build_default_snapshot_strategy_config
        from app.services.backtest.config import compute_strategy_config_hash

        start_date, as_of_date = _seed_market_history(db_engine)
        upsert_macro_daily_rows(
            [MacroDaily(obs_date=as_of_date, vix=Decimal("16.50"), eur_usd=Decimal("1.2500"))],
            engine=db_engine,
        )
        live_settings = Settings(
            _env_file=None,
            APP_ENV="local",
            BACKTEST_REQUIRE_AUTH=False,
            ACCOUNT_CAPITAL_EUR=15000.0,
            RISK_PER_TRADE_PCT=0.015,
            TP1_POLICY="r_multiple",
            TP1_R_MULTIPLE=1.5,
            TP2_R_MULTIPLE=2.5,
            PHASE1_MAX_RISK_EUR=850.0,
        )
        expected_cfg = build_default_snapshot_strategy_config(
            live_settings,
            as_of_date=as_of_date,
            engine=db_engine,
        )
        assert expected_cfg.account_size_eur == Decimal("15000.0")
        assert expected_cfg.tp1_policy == "r_multiple"
        assert expected_cfg.tp1_r_multiple == Decimal("1.5")
        assert expected_cfg.tp2_r_multiple == Decimal("2.5")
        assert expected_cfg.phase1_max_drawdown_cap_eur == Decimal("850.0")
        assert expected_cfg.fx_eur_per_usd == Decimal("0.800000")

        app.dependency_overrides[get_backtest_engine] = lambda: db_engine
        app.dependency_overrides[get_analysis_engine] = lambda: db_engine
        app.dependency_overrides[get_backtest_settings] = lambda: live_settings
        try:
            client = TestClient(app)
            resp = client.post(
                "/backtests/trade-snapshots",
                json={
                    "client_order_id": "forseti-nvda-live-defaults",
                    "account_mode": "paper",
                    "ticker": "NVDA",
                    "start_date": start_date.isoformat(),
                    "as_of_date": as_of_date.isoformat(),
                    "order_plan": {"ticker": "NVDA", "qty": 2},
                },
            )
            assert resp.status_code == 200
            body = TradeBacktestSnapshotResponse(**resp.json())
            assert body.strategy_config_hash == compute_strategy_config_hash(expected_cfg)
        finally:
            app.dependency_overrides.clear()
