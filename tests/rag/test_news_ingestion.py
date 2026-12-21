from __future__ import annotations

import sys
from types import SimpleNamespace

from app.db.models import SourceType
from app.rag.ingestion.news import CompanyNewsIngestor, SectorNewsIngestor, _parse_yf_news


def test_parse_yf_news_handles_none_nested_fields_without_crashing():
    articles = [
        None,
        {
            "content": {
                "title": "AI chips beat expectations",
                "summary": "Data center demand remained strong.",
                "canonicalUrl": None,
                "clickThroughUrl": None,
                "provider": None,
                "pubDate": None,
            },
            "link": "https://finance.yahoo.com/news/ai-chips-1",
            "publisher": "Reuters",
        },
        {
            "content": None,
            "title": "Fallback top-level title",
            "link": "https://finance.yahoo.com/news/fallback-2",
            "providerPublishTime": 1700000000,
        },
    ]

    docs = _parse_yf_news("NVDA", articles, SourceType.company_news)

    assert len(docs) == 2
    assert docs[0].source_url == "https://finance.yahoo.com/news/ai-chips-1"
    assert docs[0].publisher == "Reuters"
    assert "AI chips beat expectations" in docs[0].text
    assert docs[1].source_url == "https://finance.yahoo.com/news/fallback-2"
    assert docs[1].publisher == "Yahoo Finance"
    assert docs[1].published_at is not None


def test_robotics_sector_proxy_uses_healthy_ticker_and_handles_none_fields(monkeypatch):
    assert SectorNewsIngestor.SECTOR_PROXY_TICKERS["robotics"] != "IRBT"
    assert SectorNewsIngestor.SECTOR_PROXY_TICKERS["robotics"] == "ISRG"

    captured_proxy: list[str] = []

    class _FakeYFinance:
        @staticmethod
        def Ticker(symbol: str):
            captured_proxy.append(symbol)
            return SimpleNamespace(
                news=[
                    {
                        "content": {
                            "title": "Surgical robotics adoption grows",
                            "canonicalUrl": {"url": "https://finance.yahoo.com/news/isrg-1"},
                            "provider": None,
                        }
                    }
                ]
            )

    monkeypatch.setitem(__import__("sys").modules, "yfinance", _FakeYFinance)

    company_result = CompanyNewsIngestor().fetch("ISRG")
    sector_result = SectorNewsIngestor("robotics").fetch("SYM")

    assert len(company_result.documents) == 1
    assert captured_proxy == ["ISRG", "ISRG"]
    assert len(sector_result.documents) == 1
    assert sector_result.documents[0].ticker == "SYM"
    assert sector_result.coverage[0].detail == "sector_proxy:ISRG"


def test_neocloud_sector_proxy_uses_crwv_for_nbis_and_handles_none_fields(monkeypatch):
    assert SectorNewsIngestor.SECTOR_PROXY_TICKERS["neocloud"] == "CRWV"

    captured_proxy: list[str] = []

    class _FakeYFinance:
        @staticmethod
        def Ticker(symbol: str):
            captured_proxy.append(symbol)
            return SimpleNamespace(
                news=[
                    None,
                    {
                        "content": {
                            "title": "GPU cloud capacity expands",
                            "summary": "CoreWeave signs dedicated AI cluster lease.",
                            "canonicalUrl": None,
                            "clickThroughUrl": None,
                            "provider": None,
                            "pubDate": None,
                        },
                        "link": "https://finance.yahoo.com/news/crwv-capacity-1",
                    },
                ]
            )

    monkeypatch.setitem(sys.modules, "yfinance", _FakeYFinance)

    result = SectorNewsIngestor("neocloud").fetch("NBIS")

    assert captured_proxy == ["CRWV"]
    assert len(result.documents) == 1
    assert result.documents[0].ticker == "NBIS"
    assert result.documents[0].source_type == SourceType.sector_news
    assert result.documents[0].publisher == "Yahoo Finance"
    assert result.documents[0].source_url == "https://finance.yahoo.com/news/crwv-capacity-1"
    assert result.coverage[0].ticker == "NBIS"
    assert result.coverage[0].status == "available"
    assert result.coverage[0].detail == "sector_proxy:CRWV"


def test_diversified_sector_proxy_tickers_map_all_five_new_sectors(monkeypatch):
    expected_proxies = {
        "healthcare": ("LLY", "UNH"),
        "financials": ("JPM", "GS"),
        "industrials": ("CAT", "DE"),
        "energy": ("XOM", "CVX"),
        "consumer_staples": ("COST", "PG"),
    }
    captured_proxies: list[str] = []

    class _FakeYFinance:
        @staticmethod
        def Ticker(symbol: str):
            captured_proxies.append(symbol)
            return SimpleNamespace(
                news=[
                    {
                        "content": {
                            "title": f"{symbol} sector update",
                            "summary": "Quarterly sector momentum.",
                            "canonicalUrl": {"url": f"https://finance.yahoo.com/news/{symbol.lower()}-1"},
                            "provider": None,
                        }
                    }
                ]
            )

    monkeypatch.setitem(sys.modules, "yfinance", _FakeYFinance)

    for sector, (proxy_ticker, target_ticker) in expected_proxies.items():
        assert SectorNewsIngestor.SECTOR_PROXY_TICKERS[sector] == proxy_ticker
        result = SectorNewsIngestor(sector).fetch(target_ticker)
        assert len(result.documents) == 1
        assert result.documents[0].ticker == target_ticker
        assert result.documents[0].source_type == SourceType.sector_news
        assert result.coverage[0].detail == f"sector_proxy:{proxy_ticker}"

    assert captured_proxies == ["LLY", "JPM", "CAT", "XOM", "COST"]


def test_parse_yf_news_does_not_fabricate_now_on_malformed_pubdate():
    docs = _parse_yf_news(
        "NVDA",
        [
            {
                "content": {
                    "title": "Malformed date without fallback timestamp",
                    "pubDate": "not-a-valid-iso-timestamp",
                },
                "link": "https://finance.yahoo.com/news/bad-date-1",
            },
            {
                "content": {
                    "title": "Malformed date with providerPublishTime fallback",
                    "pubDate": "invalid-date",
                },
                "providerPublishTime": 1700000000,
                "link": "https://finance.yahoo.com/news/bad-date-2",
            },
        ],
        SourceType.company_news,
    )

    assert len(docs) == 2
    assert docs[0].published_at is None
    assert docs[1].published_at is not None
    assert int(docs[1].published_at.timestamp()) == 1700000000
