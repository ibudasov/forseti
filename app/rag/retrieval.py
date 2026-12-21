"""Retrieval service: retrieve(ticker, question, top_k) → ranked DocumentChunks."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from app.db.models import DocumentChunk, SourceQualityTier, SourceType
from app.db.repository import similarity_search
from app.rag.embedding import EmbeddingClient

logger = logging.getLogger(__name__)

DEFAULT_DATE_WINDOW_DAYS = 365
_DEFAULT_DATE_WINDOW_DAYS = DEFAULT_DATE_WINDOW_DAYS
_SECTOR_FALLBACK_SOURCE_TYPES = [SourceType.sector_news]


def retrieve(
    ticker: str,
    question: str,
    embedding_client: EmbeddingClient,
    top_k: int = 5,
    source_types: Optional[List[SourceType]] = None,
    quality_tiers: Optional[List[SourceQualityTier]] = None,
    date_window_days: int = _DEFAULT_DATE_WINDOW_DAYS,
    published_before: Optional[datetime] = None,
    engine=None,
) -> List[DocumentChunk]:
    """Return the *top_k* most relevant chunks for *ticker* and *question*.

    Falls back to sector-level chunks when the ticker-specific result set is
    smaller than *top_k // 2*.
    """
    anchor = published_before or datetime.now(timezone.utc)
    published_after = anchor - timedelta(days=date_window_days)
    query_embedding = embedding_client.embed_texts([question])[0]

    chunks = similarity_search(
        ticker=ticker,
        query_embedding=query_embedding,
        top_k=top_k,
        source_types=source_types,
        quality_tiers=quality_tiers,
        published_after=published_after,
        published_before=published_before,
        engine=engine,
    )

    if len(chunks) < top_k // 2:
        sector_chunks = similarity_search(
            ticker=ticker,
            query_embedding=query_embedding,
            top_k=top_k - len(chunks),
            source_types=_SECTOR_FALLBACK_SOURCE_TYPES,
            quality_tiers=[SourceQualityTier.secondary_reputable],
            published_after=published_after,
            published_before=published_before,
            engine=engine,
        )
        existing_ids = {c.id for c in chunks}
        chunks.extend(c for c in sector_chunks if c.id not in existing_ids)

    return chunks


def retrieve_diverse(
    ticker: str,
    question: str,
    embedding_client: EmbeddingClient,
    top_k: int = 6,
    source_types: Optional[List[SourceType]] = None,
    quality_tiers: Optional[List[SourceQualityTier]] = None,
    date_window_days: int = _DEFAULT_DATE_WINDOW_DAYS,
    published_before: Optional[datetime] = None,
    engine=None,
) -> List[DocumentChunk]:
    """Retrieve candidates across each requested source type using one shared query embedding.

    Prevents high-volume filing sections (hundreds of MD&A/risk chunks) from crowding
    out lower-volume but fresher sources (earnings releases, company news) before
    downstream diversity ranking.
    """
    if not source_types or len(source_types) == 1:
        return retrieve(
            ticker=ticker,
            question=question,
            embedding_client=embedding_client,
            top_k=top_k,
            source_types=source_types,
            quality_tiers=quality_tiers,
            date_window_days=date_window_days,
            published_before=published_before,
            engine=engine,
        )

    anchor = published_before or datetime.now(timezone.utc)
    published_after = anchor - timedelta(days=date_window_days)
    query_embedding = embedding_client.embed_texts([question])[0]
    per_source_k = max(2, top_k // len(source_types))

    combined: List[DocumentChunk] = []
    seen_ids: set[int | None] = set()
    for source_type in source_types:
        matches = similarity_search(
            ticker=ticker,
            query_embedding=query_embedding,
            top_k=per_source_k,
            source_types=[source_type],
            quality_tiers=quality_tiers,
            published_after=published_after,
            published_before=published_before,
            engine=engine,
        )
        for chunk in matches:
            if chunk.id is not None and chunk.id in seen_ids:
                continue
            seen_ids.add(chunk.id)
            combined.append(chunk)
            if len(combined) >= top_k:
                return combined

    return combined[:top_k]
