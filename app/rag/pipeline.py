"""RAG ingestion pipeline: fetch → chunk → embed → store."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List, Optional

from app.db.models import DocumentChunk
from app.db.repository import existing_document_chunk_hashes, upsert_document_chunks
from app.rag.archive import archive_raw_document
from app.rag.chunking import chunk_text
from app.rag.embedding import EmbeddingClient, embedding_usage_of
from app.rag.ingestion.base import IngestionResult, RawDocument, SourceCoverage, compute_source_hash
from app.rag.ingestion.earnings import EarningsCallIngestor
from app.rag.ingestion.edgar import SECEdgarIngestor
from app.rag.ingestion.news import CompanyNewsIngestor, SectorNewsIngestor
from app.services.cost_model import CHARACTER_USAGE_FIELD, CostEstimate, price_lines, price_usage
from app.services.redaction import redact
from app.settings import get_settings

logger = logging.getLogger(__name__)


def _build_chunks(
    doc: RawDocument,
    embeddings: List[List[float]],
    chunk_entries: list[tuple[str, object]],
) -> List[DocumentChunk]:
    now = datetime.now(timezone.utc)
    result: List[DocumentChunk] = []
    for (source_hash, text_chunk), embedding in zip(chunk_entries, embeddings):
        result.append(
            DocumentChunk(
                ticker=doc.ticker,
                source_type=doc.source_type,
                document_id=doc.document_id,
                source_url=doc.source_url,
                publisher=doc.publisher,
                title=doc.title,
                form_type=doc.form_type,
                accession_number=doc.accession_number,
                period_start=doc.period_start,
                period_end=doc.period_end,
                source_quality_tier=doc.source_quality_tier,
                source_hash=source_hash,
                published_at=doc.published_at,
                ingested_at=now,
                chunk_index=text_chunk.chunk_index,
                text=text_chunk.text,
                embedding=embedding,
            )
        )
    return result


@dataclass(frozen=True)
class IngestionSummary:
    chunk_count: int
    embedding_cost: CostEstimate
    provider_errors: tuple[str, ...] = ()
    coverage: tuple[SourceCoverage, ...] = ()


def ingest_ticker(
    ticker: str,
    embedding_client: EmbeddingClient,
    user_agent: Optional[str] = None,
    sector: Optional[str] = None,
    engine=None,
) -> int:
    """Run the full ingestion pipeline for *ticker*; return number of new chunks stored."""
    return ingest_ticker_with_cost(
        ticker, embedding_client, user_agent=user_agent, sector=sector, engine=engine
    ).chunk_count


def _close_ingestors(ingestors: list[object]) -> None:
    for ingestor in ingestors:
        close_fn = getattr(ingestor, "close", None)
        if callable(close_fn):
            close_fn()


def _prepare_new_chunk_entries(
    doc: RawDocument,
    *,
    chunk_size: int,
    overlap: int,
    seen_hashes: set[str],
    engine=None,
) -> list[tuple[str, object]]:
    text_chunks = chunk_text(doc.text, chunk_size=chunk_size, overlap=overlap)
    if not text_chunks:
        return []
    candidates: list[tuple[str, object]] = []
    for text_chunk in text_chunks:
        source_hash = compute_source_hash(doc.source_url, text_chunk.chunk_index, text_chunk.text)
        if source_hash in seen_hashes:
            continue
        seen_hashes.add(source_hash)
        candidates.append((source_hash, text_chunk))
    if not candidates:
        return []
    already_stored = existing_document_chunk_hashes([h for h, _ in candidates], engine=engine)
    return [(h, tc) for h, tc in candidates if h not in already_stored]


def ingest_ticker_with_cost(
    ticker: str,
    embedding_client: EmbeddingClient,
    user_agent: Optional[str] = None,
    sector: Optional[str] = None,
    engine=None,
) -> IngestionSummary:
    """Run the full ingestion pipeline for *ticker*; return chunk count and embedding cost."""
    usage = embedding_usage_of(embedding_client)
    characters_before = usage.characters if usage is not None else 0
    settings = get_settings()
    chunk_size = settings.CHUNK_SIZE_TOKENS
    overlap = settings.CHUNK_OVERLAP_TOKENS
    edgar_user_agent = user_agent or settings.EDGAR_USER_AGENT

    ingestors: list[object] = [
        SECEdgarIngestor(user_agent=edgar_user_agent),
        CompanyNewsIngestor(),
        EarningsCallIngestor(
            transcript_url_template=getattr(settings, "EARNINGS_TRANSCRIPT_URL_TEMPLATE", None),
        ),
    ]
    if sector:
        ingestors.append(SectorNewsIngestor(sector=sector))

    raw_document_dir = getattr(settings, "RAW_DOCUMENT_DIR", None)
    all_chunks: List[DocumentChunk] = []
    seen_hashes: set[str] = set()
    all_coverage: list[SourceCoverage] = []
    provider_errors: list[str] = []
    try:
        for ingestor in ingestors:
            result: IngestionResult = ingestor.fetch(ticker)
            for cov in result.coverage:
                all_coverage.append(cov)
                if cov.status == "provider_error":
                    redacted_detail = redact(cov.detail)
                    logger.warning(
                        "rag_ingestor_provider_error ticker=%s source=%s detail=%s",
                        ticker,
                        cov.source_type.value,
                        redacted_detail,
                    )
                    provider_errors.append(f"{cov.source_type.value}:{redacted_detail}")
            for doc in result.documents:
                archive_raw_document(doc, raw_document_dir)
                new_entries = _prepare_new_chunk_entries(
                    doc,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    seen_hashes=seen_hashes,
                    engine=engine,
                )
                if not new_entries:
                    continue
                texts = [tc.text for _, tc in new_entries]
                try:
                    embeddings = embedding_client.embed_texts(texts)
                except Exception as exc:
                    logger.warning("Embedding failed for %s (%s): %s", ticker, doc.source_url, redact(str(exc)))
                    raise RuntimeError(f"Google embedding failed for {ticker}") from exc

                all_chunks.extend(_build_chunks(doc, embeddings, new_entries))
    finally:
        _close_ingestors(ingestors)

    upsert_document_chunks(all_chunks, engine=engine)
    logger.info("Ingested %d chunks for %s", len(all_chunks), ticker)
    return IngestionSummary(
        chunk_count=len(all_chunks),
        embedding_cost=_embedding_cost(usage, characters_before),
        provider_errors=tuple(provider_errors),
        coverage=tuple(all_coverage),
    )


def _embedding_cost(usage, characters_before: int) -> CostEstimate:
    if usage is None:
        return price_lines([]).estimate
    return price_usage(usage.model, {CHARACTER_USAGE_FIELD: usage.characters - characters_before})
