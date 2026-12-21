from __future__ import annotations

import json
from pathlib import Path

from app.db.models import SectorTag
from app.ingestion.universe import UNIVERSE

REPO_ROOT = Path(__file__).resolve().parent.parent
TRUST_TICKERS_PATH = REPO_ROOT / "scripts" / "trust_tickers.json"


def _load_trust_tickers() -> list[dict[str, str]]:
    payload = json.loads(TRUST_TICKERS_PATH.read_text(encoding="utf-8"))
    return list(payload["tickers"])


def test_trust_tickers_covers_all_sectors_including_diversified_sectors() -> None:
    entries = _load_trust_tickers()
    expected_sectors = {sector.value for sector in SectorTag}
    covered_sectors = {entry["sector"] for entry in entries}

    assert len(expected_sectors) == 13
    assert covered_sectors == expected_sectors
    assert any(entry["ticker"] == "CRWV" and entry["sector"] == SectorTag.neocloud.value for entry in entries)
    for ticker, sector in (
        ("LLY", SectorTag.healthcare.value),
        ("JPM", SectorTag.financials.value),
        ("CAT", SectorTag.industrials.value),
        ("XOM", SectorTag.energy.value),
        ("COST", SectorTag.consumer_staples.value),
    ):
        assert any(entry["ticker"] == ticker and entry["sector"] == sector for entry in entries)


def test_trust_tickers_all_exist_in_universe_with_matching_sector() -> None:
    entries = _load_trust_tickers()
    universe_by_ticker = {security.ticker: security for security in UNIVERSE}

    for entry in entries:
        ticker = entry["ticker"]
        assert ticker in universe_by_ticker
        assert universe_by_ticker[ticker].sector_tag.value == entry["sector"]
