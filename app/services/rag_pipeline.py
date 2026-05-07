"""
RAG Pipeline — end-to-end retrieval augmented generation:

  Ingest: load → parse → smart chunk → embed → store
  Retrieve: embed query → ANN search → re-rank → format context

Design decisions:
  - Chunking respects sentence boundaries (no mid-sentence splits).
  - Embeddings are batched to avoid OOM on large corpora.
  - FAISS is the default vector store (CPU-friendly, no external service).
  - Re-ranking uses a cross-encoder (better precision than bi-encoder alone).
  - All disk I/O is async-wrapped via asyncio.to_thread.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import pickle
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import settings
from app.core.exceptions import (
    DocumentParseError,
    EmbeddingError,
    UnsupportedFileTypeError,
    VectorStoreError,
)
from app.core.logging import Timer, get_logger
from app.core.schemas import DocumentStatus, SourceChunk

logger = get_logger(__name__)


# ── Document model ─────────────────────────────────────────────────────────────

@dataclass
class ParsedDocument:
    document_id: str
    source_name: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()


@dataclass
class Chunk:
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: np.ndarray | None = None


# ── Document Loader ────────────────────────────────────────────────────────────

class DocumentLoader:
    """Loads and extracts raw text from various file formats."""

    async def load(self, file_path: str | Path, source_name: str) -> ParsedDocument:
        path = Path(file_path)
        ext = path.suffix.lstrip(".").lower()

        if ext not in settings.allowed_extensions_list:
            raise UnsupportedFileTypeError(
                f"File type '.{ext}' not allowed",
                allowed=settings.allowed_extensions_list,
            )

        loader_fn = {
            "pdf": self._load_pdf,
            "txt": self._load_text,
            "md": self._load_text,
            "docx": self._load_docx,
        }.get(ext)

        if loader_fn is None:
            raise UnsupportedFileTypeError(f"No loader for .{ext}")

        content, metadata = await asyncio.to_thread(loader_fn, path)
        return ParsedDocument(
            document_id=str(uuid.uuid4()),
            source_name=source_name,
            content=content,
            metadata={**metadata, "file_path": str(path), "file_type": ext},
        )

    def _load_text(self, path: Path) -> tuple[str, dict]:
        try:
            return path.read_text(encoding="utf-8", errors="replace"), {}
        except OSError as e:
            raise DocumentParseError(f"Failed to read text file: {e}") from e

    def _load_pdf(self, path: Path) -> tuple[str, dict]:
        try:
            import pypdf  # type: ignore

            reader = pypdf.PdfReader(str(path))
            pages: list[str] = []
            for page in reader.pages:
                text = page.extract_text() or ""
                pages.append(text.strip())

            return "\n\n".join(pages), {
                "page_count": len(reader.pages),
                "pdf_info": {k: str(v) for k, v in (reader.metadata or {}).items()},
            }
        except Exception as e:
            raise DocumentParseError(f"PDF parse failed: {e}") from e

    def _load_docx(self, path: Path) -> tuple[str, dict]:
        try:
            import docx  # type: ignore

            doc = docx.Document(str(path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs), {
                "paragraph_count": len(paragraphs)
            }
        except Exception as e:
            raise DocumentParseError(f"DOCX parse failed: {e}") from e


# ── Smart Chunker ──────────────────────────────────────────────────────────────

class SmartChunker:
    """
    Sentence-aware chunking with configurable overlap.
    Strategy:
      1. Split into sentences using a simple regex (avoids heavy NLP dependencies).
      2. Greedily accumulate sentences until chunk_size tokens is reached.
      3. Backtrack by overlap_sentences for the next chunk.
    This avoids cutting in the middle of sentences, which degrades retrieval quality.
    """

    # Sentence boundary: period/!/? followed by space and capital, or newline.
    _SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?:\n\s*\n)+")

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    def chunk(self, document: ParsedDocument) -> list[Chunk]:
        sentences = self._split_sentences(document.content)
        if not sentences:
            return []

        chunks: list[Chunk] = []
        current_sentences: list[str] = []
        current_length = 0
        chunk_index = 0

        for sentence in sentences:
            sentence_len = len(sentence.split())

            # If adding this sentence exceeds chunk_size, flush
            if current_sentences and current_length + sentence_len > self.chunk_size:
                chunk_text = " ".join(current_sentences)
                chunks.append(
                    Chunk(
                        chunk_id=str(uuid.uuid4()),
                        document_id=document.document_id,
                        document_name=document.source_name,
                        content=chunk_text,
                        chunk_index=chunk_index,
                        metadata={
                            **document.metadata,
                            "chunk_size_words": current_length,
                        },
                    )
                )
                chunk_index += 1

                # Overlap: keep the last N words worth of sentences
                overlap_sentences = self._compute_overlap(current_sentences)
                current_sentences = overlap_sentences
                current_length = sum(len(s.split()) for s in current_sentences)

            current_sentences.append(sentence)
            current_length += sentence_len

        # Flush remainder
        if current_sentences:
            chunks.append(
                Chunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document.document_id,
                    document_name=document.source_name,
                    content=" ".join(current_sentences),
                    chunk_index=chunk_index,
                    metadata={**document.metadata, "chunk_size_words": current_length},
                )
            )

        logger.info(
            "Document chunked",
            document_id=document.document_id,
            total_chunks=len(chunks),
            avg_chunk_words=round(
                sum(len(c.content.split()) for c in chunks) / max(len(chunks), 1)
            ),
        )
        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        raw = self._SENTENCE_RE.split(text.strip())
        return [s.strip() for s in raw if s.strip()]

    def _compute_overlap(self, sentences: list[str]) -> list[str]:
        """Return trailing sentences whose total word count <= chunk_overlap."""
        overlap: list[str] = []
        total = 0
        for sentence in reversed(sentences):
            count = len(sentence.split())
            if total + count > self.chunk_overlap:
                break
            overlap.insert(0, sentence)
            total += count
        return overlap


# ── Embedding Service ──────────────────────────────────────────────────────────

class EmbeddingService:
    """
    Wraps sentence-transformers for local embedding generation.
    Batched to keep memory bounded.
    """

    def __init__(self) -> None:
        self._model: Any = None  # Lazy-loaded

    def _ensure_model(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                self._model = SentenceTransformer(settings.EMBEDDING_MODEL)
                logger.info("Embedding model loaded", model=settings.EMBEDDING_MODEL)
            except ImportError as e:
                raise EmbeddingError(
                    "sentence-transformers not installed. Run: pip install sentence-transformers"
                ) from e

    async def embed_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Embed a list of texts, returning one vector per text."""
        if not texts:
            return []

        def _sync_embed() -> list[np.ndarray]:
            self._ensure_model()
            embeddings = self._model.encode(
                texts,
                batch_size=settings.EMBEDDING_BATCH_SIZE,
                show_progress_bar=False,
                normalize_embeddings=True,  # Cosine similarity via dot product
                convert_to_numpy=True,
            )
            return [embeddings[i] for i in range(len(texts))]

        try:
            return await asyncio.to_thread(_sync_embed)
        except Exception as e:
            raise EmbeddingError(f"Embedding failed: {e}") from e

    async def embed_query(self, query: str) -> np.ndarray:
        results = await self.embed_texts([query])
        return results[0]


# ── Vector Store ───────────────────────────────────────────────────────────────

class FAISSVectorStore:
    """
    FAISS-backed vector store with metadata persistence alongside the index.
    Index file: {path}/index.faiss
    Metadata file: {path}/metadata.pkl
    """

    INDEX_FILE = "index.faiss"
    META_FILE = "metadata.pkl"

    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._path.mkdir(parents=True, exist_ok=True)
        self._index: Any = None
        self._metadata: list[dict] = []  # Parallel to index vectors
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        idx_file = self._path / self.INDEX_FILE
        meta_file = self._path / self.META_FILE
        if idx_file.exists() and meta_file.exists():
            try:
                import faiss  # type: ignore

                self._index = faiss.read_index(str(idx_file))
                with open(meta_file, "rb") as f:
                    self._metadata = pickle.load(f)
                logger.info(
                    "FAISS index loaded",
                    vectors=self._index.ntotal,
                    path=str(self._path),
                )
            except Exception as e:
                logger.warning("Failed to load FAISS index, starting fresh", error=str(e))

    def _save(self) -> None:
        import faiss  # type: ignore

        faiss.write_index(self._index, str(self._path / self.INDEX_FILE))
        with open(self._path / self.META_FILE, "wb") as f:
            pickle.dump(self._metadata, f)

    def _init_index(self, dim: int) -> None:
        import faiss  # type: ignore

        # IVF index for large corpora; flat for small
        if len(self._metadata) < 1000:
            self._index = faiss.IndexFlatIP(dim)  # Inner product (cosine on normalized vecs)
        else:
            nlist = min(int(len(self._metadata) ** 0.5), 256)
            quantizer = faiss.IndexFlatIP(dim)
            self._index = faiss.IndexIVFFlat(quantizer, dim, nlist)

    async def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add embedded chunks to the index."""
        if not chunks or not any(c.embedding is not None for c in chunks):
            raise VectorStoreError("Chunks must have embeddings before adding")

        def _sync_add() -> None:
            embedded = [c for c in chunks if c.embedding is not None]
            vecs = np.stack([c.embedding for c in embedded]).astype(np.float32)
            dim = vecs.shape[1]

            if self._index is None:
                self._init_index(dim)
                if hasattr(self._index, "train"):
                    self._index.train(vecs)

            self._index.add(vecs)
            for chunk in embedded:
                self._metadata.append({
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "document_name": chunk.document_name,
                    "content": chunk.content,
                    "chunk_index": chunk.chunk_index,
                    "metadata": chunk.metadata,
                })
            self._save()

        await asyncio.to_thread(_sync_add)
        logger.info("Chunks added to FAISS", count=len(chunks))

    async def search(self, query_vec: np.ndarray, top_k: int = 6) -> list[SourceChunk]:
        """Return top_k most similar chunks."""
        if self._index is None or self._index.ntotal == 0:
            return []

        def _sync_search() -> list[SourceChunk]:
            q = query_vec.astype(np.float32).reshape(1, -1)
            k = min(top_k, self._index.ntotal)
            scores, indices = self._index.search(q, k)

            results: list[SourceChunk] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                meta = self._metadata[idx]
                if score < settings.MIN_RELEVANCE_SCORE:
                    continue
                results.append(SourceChunk(
                    chunk_id=meta["chunk_id"],
                    document_id=meta["document_id"],
                    document_name=meta["document_name"],
                    content=meta["content"],
                    score=float(score),
                    metadata=meta.get("metadata", {}),
                ))
            return results

        return await asyncio.to_thread(_sync_search)

    async def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document. Rebuilds the index."""
        indices_to_keep = [
            i for i, m in enumerate(self._metadata) if m["document_id"] != document_id
        ]
        removed = len(self._metadata) - len(indices_to_keep)
        if removed == 0:
            return 0

        def _sync_rebuild() -> None:
            import faiss  # type: ignore

            old_meta = self._metadata
            old_vecs_count = self._index.ntotal if self._index else 0

            if not indices_to_keep:
                self._index = None
                self._metadata = []
                self._save()
                return

            all_vecs = np.zeros(
                (old_vecs_count, settings.EMBEDDING_DIMENSION), dtype=np.float32
            )
            if old_vecs_count > 0 and isinstance(self._index, faiss.IndexFlatIP):
                for i in range(min(old_vecs_count, len(all_vecs))):
                    all_vecs[i] = self._index.reconstruct(i)

            kept_vecs = all_vecs[indices_to_keep]
            self._metadata = [old_meta[i] for i in indices_to_keep]
            self._init_index(kept_vecs.shape[1])
            self._index.add(kept_vecs)
            self._save()

        await asyncio.to_thread(_sync_rebuild)
        return removed


# ── Re-ranker ──────────────────────────────────────────────────────────────────

class CrossEncoderReranker:
    """
    Re-ranks retrieved chunks using a cross-encoder model.
    Cross-encoders are slower but more accurate than bi-encoders for re-ranking.
    Falls back to original order if model unavailable.
    """

    def __init__(self) -> None:
        self._model: Any = None

    def _try_load(self) -> bool:
        try:
            from sentence_transformers.cross_encoder import CrossEncoder  # type: ignore

            self._model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            return True
        except Exception:
            return False

    async def rerank(
        self,
        query: str,
        chunks: list[SourceChunk],
        top_k: int,
    ) -> list[SourceChunk]:
        if not chunks:
            return chunks

        if self._model is None and not self._try_load():
            # Graceful degradation: return top_k by original score
            return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_k]

        def _sync_rerank() -> list[SourceChunk]:
            pairs = [[query, c.content] for c in chunks]
            scores = self._model.predict(pairs)
            ranked = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
            for score, chunk in ranked:
                chunk.score = float(score)
            return [chunk for _, chunk in ranked[:top_k]]

        return await asyncio.to_thread(_sync_rerank)


# ── RAG Pipeline (orchestrator) ────────────────────────────────────────────────

class RAGPipeline:
    """
    Orchestrates the full RAG lifecycle.
    Ingest: file → parse → chunk → embed → store
    Query: embed → retrieve → rerank → assemble context
    """

    def __init__(self) -> None:
        self._loader = DocumentLoader()
        self._chunker = SmartChunker()
        self._embedder = EmbeddingService()
        self._store = FAISSVectorStore(settings.vector_store_path)
        self._reranker = CrossEncoderReranker()

    async def ingest_file(
        self,
        file_path: str,
        source_name: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[str, int]:
        """
        Full ingest pipeline.
        Returns (document_id, chunk_count).
        """
        with Timer(logger, "document_ingest", source=source_name):
            # 1. Parse
            doc = await self._loader.load(file_path, source_name)
            logger.info(
                "Document parsed",
                document_id=doc.document_id,
                chars=len(doc.content),
            )

            # 2. Chunk
            chunker = (
                SmartChunker(chunk_size, chunk_overlap)
                if (chunk_size or chunk_overlap)
                else self._chunker
            )
            chunks = chunker.chunk(doc)
            if not chunks:
                raise DocumentParseError("Document produced zero chunks — possibly empty")

            # 3. Embed
            texts = [c.content for c in chunks]
            embeddings = await self._embedder.embed_texts(texts)
            for chunk, emb in zip(chunks, embeddings):
                chunk.embedding = emb

            # 4. Store
            await self._store.add_chunks(chunks)

        return doc.document_id, len(chunks)

    async def ingest_text(
        self,
        content: str,
        source_name: str,
        metadata: dict | None = None,
    ) -> tuple[str, int]:
        """Ingest raw text directly (no file needed)."""
        doc = ParsedDocument(
            document_id=str(uuid.uuid4()),
            source_name=source_name,
            content=content,
            metadata=metadata or {},
        )
        chunks = self._chunker.chunk(doc)
        if not chunks:
            return doc.document_id, 0

        texts = [c.content for c in chunks]
        embeddings = await self._embedder.embed_texts(texts)
        for chunk, emb in zip(chunks, embeddings):
            chunk.embedding = emb

        await self._store.add_chunks(chunks)
        return doc.document_id, len(chunks)

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[SourceChunk]:
        """
        Query the knowledge base.
        Returns reranked, relevance-scored chunks.
        """
        k = top_k or settings.TOP_K_RETRIEVAL

        with Timer(logger, "rag_retrieve", query_preview=query[:80]):
            # 1. Embed query
            query_vec = await self._embedder.embed_query(query)

            # 2. ANN retrieval (fetch more than needed for reranking)
            candidates = await self._store.search(query_vec, top_k=k * 2)
            logger.info("RAG candidates retrieved", count=len(candidates))

            if not candidates:
                return []

            # 3. Re-rank
            reranked = await self._reranker.rerank(
                query=query,
                chunks=candidates,
                top_k=settings.TOP_K_RERANK,
            )

        return reranked

    def build_context(
        self, chunks: list[SourceChunk], max_length: int | None = None
    ) -> str:
        """
        Assemble retrieved chunks into a prompt context block.
        Truncates to max_length to stay within model context window.
        """
        max_len = max_length or settings.MAX_CONTEXT_LENGTH
        parts: list[str] = []
        total = 0

        for i, chunk in enumerate(chunks, 1):
            header = f"[Source {i}: {chunk.document_name} (score: {chunk.score:.2f})]"
            block = f"{header}\n{chunk.content}"
            block_len = len(block)

            if total + block_len > max_len:
                remaining = max_len - total
                if remaining > 100:
                    block = block[:remaining] + "…"
                    parts.append(block)
                break

            parts.append(block)
            total += block_len

        return "\n\n---\n\n".join(parts)

    async def delete_document(self, document_id: str) -> int:
        return await self._store.delete_document(document_id)


# ── Singleton ─────────────────────────────────────────────────────────────────
_pipeline: RAGPipeline | None = None


def get_rag_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline