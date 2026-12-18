from __future__ import annotations

import logging
from datetime import date, datetime
from decimal import Decimal

import pandas as pd
import yfinance as yf

from app.db.models import MacroDaily
from app.db.repository import upsert_macro_daily_rows
from app.settings import get_settings

logger = logging.getLogger(__name__)
_FX_QUANT = Decimal("0.000001")
_FX_TICKER = "EURUSD=X"


def _flatten_column_label(column: object) -> str:
    if not isinstance(column, tuple):
        return str(column)
    labels = [str(label) for label in column if label is not None]
    for preferred in ("Close", "Open"):
        if preferred in labels:
            return preferred
    return labels[-1] if labels else str(column)


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(frame.columns, pd.MultiIndex):
        return frame

    normalized = frame.copy()
    normalized.columns = [_flatten_column_label(column) for column in normalized.columns]
    return normalized


def _to_obs_date(index_value: object) -> date:
    if isinstance(index_value, datetime):
        return index_value.date()
    if isinstance(index_value, date):
        return index_value
    date_fn = getattr(index_value, "date", None)
    if callable(date_fn):
        resolved = date_fn()
        if isinstance(resolved, date):
            return resolved
    return pd.Timestamp(str(index_value)).date()


def fetch_fx_history(*, period: str | None = None) -> pd.DataFrame:
    resolved_period = period or get_settings().INGEST_PRICE_PERIOD
    return yf.download(
        _FX_TICKER,
        period=resolved_period,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )


def to_fx_macro_rows(frame: pd.DataFrame) -> list[MacroDaily]:
    if frame.empty:
        return []

    normalized_frame = _flatten_columns(frame)
    if "Close" not in normalized_frame.columns:
        return []

    numeric_close = pd.to_numeric(normalized_frame["Close"], errors="coerce")
    filtered_frame = normalized_frame[numeric_close.notna() & (numeric_close > 0)]
    rows: list[MacroDaily] = []
    for index_value, row in filtered_frame.iterrows():
        rows.append(
            MacroDaily(
                obs_date=_to_obs_date(index_value),
                eur_usd=Decimal(str(row["Close"])).quantize(_FX_QUANT),
            )
        )
    return rows


def ingest_fx(engine=None, *, period: str | None = None) -> int:
    frame = fetch_fx_history() if period is None else fetch_fx_history(period=period)
    if frame.empty:
        raise ValueError("empty FX frame")
    rows = to_fx_macro_rows(frame)
    if not rows:
        raise ValueError("no valid FX rows after mapping")
    upsert_macro_daily_rows(rows, engine=engine)
    logger.info("fx_ingested: rows=%s", len(rows))
    return len(rows)
