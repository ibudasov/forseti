from __future__ import annotations

from datetime import date
from decimal import Decimal

import pandas as pd
import pytest
from sqlmodel import Session, select

from app.db.models import MacroDaily
from app.db.repository import get_latest_eur_usd, upsert_macro_daily_rows
from app.ingestion.fx import ingest_fx, to_fx_macro_rows


class TestFxIngestion:
    def test_to_fx_macro_rows_maps_multiindex_close_column(self):
        index = pd.DatetimeIndex([pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")])
        frame = pd.DataFrame(
            {
                ("Close", "EURUSD=X"): [1.0843219, 1.09],
                ("Open", "EURUSD=X"): [1.08, 1.085],
            },
            index=index,
        )

        rows = to_fx_macro_rows(frame)

        assert len(rows) == 2
        assert rows[0].obs_date == date(2026, 1, 2)
        assert rows[0].eur_usd == Decimal("1.084322")
        assert rows[0].vix is None
        assert rows[1].obs_date == date(2026, 1, 3)
        assert rows[1].eur_usd == Decimal("1.090000")

    def test_to_fx_macro_rows_maps_flat_close_column(self):
        index = pd.DatetimeIndex([pd.Timestamp("2026-02-10")])
        frame = pd.DataFrame({"Open": [1.10], "Close": [1.105678]}, index=index)

        rows = to_fx_macro_rows(frame)

        assert len(rows) == 1
        assert rows[0].obs_date == date(2026, 2, 10)
        assert rows[0].eur_usd == Decimal("1.105678")

    def test_to_fx_macro_rows_filters_nan_and_non_positive_close(self):
        index = pd.DatetimeIndex(
            [
                pd.Timestamp("2026-01-02"),
                pd.Timestamp("2026-01-03"),
                pd.Timestamp("2026-01-04"),
                pd.Timestamp("2026-01-05"),
            ]
        )
        frame = pd.DataFrame(
            {"Close": [float("nan"), 0.0, -1.05, 1.112233]},
            index=index,
        )

        rows = to_fx_macro_rows(frame)

        assert len(rows) == 1
        assert rows[0].obs_date == date(2026, 1, 5)
        assert rows[0].eur_usd == Decimal("1.112233")

    def test_to_fx_macro_rows_returns_empty_for_empty_or_missing_close(self):
        assert to_fx_macro_rows(pd.DataFrame()) == []
        no_close = pd.DataFrame({"Open": [1.1]}, index=pd.DatetimeIndex([pd.Timestamp("2026-01-02")]))
        assert to_fx_macro_rows(no_close) == []

    def test_ingest_fx_upserts_rows_and_preserves_existing_vix(self, db_engine, monkeypatch):
        upsert_macro_daily_rows(
            [MacroDaily(obs_date=date(2026, 1, 2), vix=Decimal("22.500"))],
            engine=db_engine,
        )

        frame = pd.DataFrame(
            {"Close": [1.095000, 1.102500]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")]),
        )
        observed_periods: list[str | None] = []

        def fake_fetch(*, period: str | None = None) -> pd.DataFrame:
            observed_periods.append(period)
            return frame

        monkeypatch.setattr("app.ingestion.fx.fetch_fx_history", fake_fetch)

        count = ingest_fx(engine=db_engine, period="5y")

        assert count == 2
        assert observed_periods == ["5y"]
        assert get_latest_eur_usd(engine=db_engine) == Decimal("1.102500")
        with Session(db_engine) as session:
            day_one = session.exec(select(MacroDaily).where(MacroDaily.obs_date == date(2026, 1, 2))).one()
            assert day_one.vix == Decimal("22.500")
            assert day_one.eur_usd == Decimal("1.095000")

    def test_ingest_fx_raises_on_empty_or_all_invalid_frame(self, db_engine, monkeypatch):
        monkeypatch.setattr("app.ingestion.fx.fetch_fx_history", lambda **_: pd.DataFrame())
        with pytest.raises(ValueError, match="empty FX frame"):
            ingest_fx(engine=db_engine)

        invalid_frame = pd.DataFrame(
            {"Close": [float("nan"), 0.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-03")]),
        )
        monkeypatch.setattr("app.ingestion.fx.fetch_fx_history", lambda **_: invalid_frame)
        with pytest.raises(ValueError, match="no valid FX rows after mapping"):
            ingest_fx(engine=db_engine)
