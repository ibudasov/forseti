from __future__ import annotations

from datetime import datetime, timezone

from app.db.models import DocumentChunk, SourceQualityTier, SourceType
from app.rag import retrieval


class _CountingEmbeddingClient:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.1, 0.2, 0.3] for _ in texts]


def _chunk(chunk_id: int, source_type: SourceType) -> DocumentChunk:
    return DocumentChunk(
        id=chunk_id,
        ticker="PLTR",
        source_type=source_type,
        document_id=f"doc-{chunk_id}",
        source_url=f"https://example.com/{chunk_id}",
        source_hash=f"hash-{chunk_id}",
        source_quality_tier=SourceQualityTier.primary_regulatory,
        published_at=datetime(2026, 11, 1, tzinfo=timezone.utc),
        chunk_index=0,
        text=f"Chunk {chunk_id} ({source_type.value})",
        embedding=[0.1, 0.2, 0.3],
    )


def test_retrieve_diverse_embeds_once_and_queries_each_source_type(monkeypatch):
    client = _CountingEmbeddingClient()
    queried_source_types: list[list[SourceType] | None] = []
    chunks_by_source = {
        SourceType.filing_mda: [_chunk(1, SourceType.filing_mda), _chunk(2, SourceType.filing_mda)],
        SourceType.earnings_release: [_chunk(3, SourceType.earnings_release)],
        SourceType.company_news: [_chunk(4, SourceType.company_news), _chunk(5, SourceType.company_news)],
    }

    def fake_similarity_search(
        *,
        ticker,
        query_embedding,
        top_k,
        source_types,
        quality_tiers,
        published_after,
        published_before,
        engine,
    ):
        del ticker, query_embedding, top_k, quality_tiers, published_after, published_before, engine
        queried_source_types.append(source_types)
        assert source_types is not None and len(source_types) == 1
        return list(chunks_by_source.get(source_types[0], []))

    monkeypatch.setattr(retrieval, "similarity_search", fake_similarity_search)

    result = retrieval.retrieve_diverse(
        ticker="PLTR",
        question="What explains recent revenue growth?",
        embedding_client=client,
        top_k=6,
        source_types=[
            SourceType.filing_mda,
            SourceType.earnings_release,
            SourceType.company_news,
        ],
    )

    assert len(client.calls) == 1
    assert queried_source_types == [
        [SourceType.filing_mda],
        [SourceType.earnings_release],
        [SourceType.company_news],
    ]
    assert [chunk.source_type for chunk in result] == [
        SourceType.filing_mda,
        SourceType.filing_mda,
        SourceType.earnings_release,
        SourceType.company_news,
        SourceType.company_news,
    ]


def test_retrieve_diverse_uses_365_day_window_relative_to_published_before(monkeypatch):
    client = _CountingEmbeddingClient()
    captured_windows: list[tuple[datetime | None, datetime | None]] = []

    def fake_similarity_search(
        *,
        ticker,
        query_embedding,
        top_k,
        source_types,
        quality_tiers,
        published_after,
        published_before,
        engine,
    ):
        del ticker, query_embedding, top_k, source_types, quality_tiers, engine
        captured_windows.append((published_after, published_before))
        return []

    monkeypatch.setattr(retrieval, "similarity_search", fake_similarity_search)
    snapshot = datetime(2026, 9, 8, 23, 59, 59, tzinfo=timezone.utc)

    retrieval.retrieve_diverse(
        ticker="PLTR",
        question="What are the main risks?",
        embedding_client=client,
        source_types=[SourceType.filing_mda, SourceType.company_news],
        published_before=snapshot,
    )

    assert len(captured_windows) == 2
    for published_after, published_before in captured_windows:
        assert published_before == snapshot
        assert published_after is not None
        assert (published_before - published_after).days == retrieval.DEFAULT_DATE_WINDOW_DAYS == 365


def test_retrieve_diverse_never_exceeds_top_k(monkeypatch):
    client = _CountingEmbeddingClient()
    chunks_by_source = {
        SourceType.filing_mda: [_chunk(1, SourceType.filing_mda), _chunk(2, SourceType.filing_mda)],
        SourceType.earnings_release: [_chunk(3, SourceType.earnings_release), _chunk(4, SourceType.earnings_release)],
        SourceType.company_news: [_chunk(5, SourceType.company_news), _chunk(6, SourceType.company_news)],
    }

    monkeypatch.setattr(
        retrieval,
        "similarity_search",
        lambda *, source_types, **kwargs: list(chunks_by_source[source_types[0]]),
    )

    result = retrieval.retrieve_diverse(
        ticker="PLTR",
        question="Risks?",
        embedding_client=client,
        top_k=3,
        source_types=[SourceType.filing_mda, SourceType.earnings_release, SourceType.company_news],
    )

    assert len(result) == 3
