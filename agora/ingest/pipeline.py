"""End-to-end ingestion pipeline for SERAPH substrates.

Stages:

    1. Convert source -> markdown via :func:`preprocess.to_markdown`
    2. Chunk markdown -> list[Chunk] via :func:`chunker.chunk_markdown`
    3. Compute document hash for change detection
    4. Commit each chunk to the substrate with rich metadata

The pipeline works directly with a SeraphStore (or any object providing
a ``put(content, metadata=)`` method that returns a frame_id string).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from .chunker import chunk_markdown, embedding_text
from .manifest import IngestManifest
from .preprocess import to_markdown


class FrameCommitter(Protocol):
    """Minimal interface for committing frames to a substrate.

    SeraphStore satisfies this via its ``put()`` method. Any object
    implementing ``put(content: str, metadata: dict) -> str`` works.
    """

    def put(self, content: str, *, metadata: dict[str, Any]) -> str: ...


@dataclass
class IngestReport:
    """Summary of one document's ingestion."""

    source_path: str
    document_id: str
    document_hash: str
    chunks_committed: int
    frame_ids: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    chunks_skipped: int = 0
    notes: list[str] = field(default_factory=list)

    # Re-ingest tracking
    status: str = "ingested"  # "ingested" | "unchanged" | "updated"
    superseded_frame_ids: list[str] = field(default_factory=list)


@dataclass
class BulkIngestReport:
    """Aggregate report across many documents."""

    files_seen: int = 0
    files_ingested: int = 0
    files_unchanged: int = 0
    files_updated: int = 0
    files_failed: int = 0
    chunks_committed: int = 0
    chunks_superseded: int = 0
    duration_s: float = 0.0
    per_file: list[IngestReport] = field(default_factory=list)
    failures: list[tuple[str, str]] = field(default_factory=list)  # (path, error)


def _document_hash(content: str) -> str:
    """SHA-256 of the canonical markdown content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _document_id_from_path(path: Path) -> str:
    """Default document_id: just the filename."""
    return path.name


class IngestPipeline:
    """Orchestrates document ingestion into a SERAPH substrate.

    Usage::

        pipeline = IngestPipeline(store, manifest)
        report = pipeline.ingest_file(Path("docs/policy.md"))
        print(f"Committed {report.chunks_committed} chunks in {report.duration_s:.2f}s")

    Parameters
    ----------
    store : FrameCommitter
        Anything with a ``put(content, metadata=)`` method. Typically
        a ``SeraphStore`` or a ``KnowledgeBase`` (which delegates to
        its internal store).
    manifest : IngestManifest
        The sidecar manifest for re-ingest detection and supersession
        tracking. Pass ``None`` to disable manifest tracking (every
        ingest is treated as fresh).
    target_tokens : int
        Target chunk size for the markdown chunker.
    min_tokens : int
        Minimum chunk size (smaller trailing chunks get merged).
    max_tokens : int
        Maximum chunk size (atomic blocks exceeding this are emitted
        as-is rather than split).
    heading_aware : bool
        If True (default), use heading-aware markdown chunking with
        H1/H2 hard splits. If False, chunk by paragraph boundaries
        only (useful for non-document content like logs or transcripts).
    """

    def __init__(
        self,
        store: FrameCommitter,
        manifest: Optional[IngestManifest] = None,
        target_tokens: int = 350,
        min_tokens: int = 80,
        max_tokens: int = 700,
        heading_aware: bool = True,
    ) -> None:
        self._store = store
        self._manifest = manifest
        self._target_tokens = target_tokens
        self._min_tokens = min_tokens
        self._max_tokens = max_tokens
        self._heading_aware = heading_aware

    def ingest_file(
        self,
        path: Path | str,
        document_id: Optional[str] = None,
        extra_metadata: Optional[dict[str, Any]] = None,
        force: bool = False,
        occurred_at: Optional[int] = None,
    ) -> IngestReport:
        """Ingest one file into the substrate with re-ingest detection.

        Behavior depends on whether the document was previously ingested
        (per the sidecar manifest):

        - **First ingest** (document_id not in manifest): chunks are
          committed and the manifest records them as current.
        - **Re-ingest, unchanged** (same document_hash): no work is done;
          the report has ``status="unchanged"`` and ``chunks_committed=0``.
          Pass ``force=True`` to re-commit anyway.
        - **Re-ingest, changed** (different document_hash): the prior
          frames are pushed to manifest history as superseded, new chunks
          are committed, and the manifest's current pointer is updated.
          The report has ``status="updated"`` and lists the superseded
          frame_ids.

        Parameters
        ----------
        path : Path
            Source file. Format detected from suffix; converted to markdown
            if needed via markitdown.
        document_id : Optional[str]
            Explicit document identifier. Defaults to ``path.name``.
        extra_metadata : Optional[dict]
            Additional per-chunk metadata to merge into each chunk's commit.
        force : bool
            Re-commit even if the document hash is unchanged.

        Returns
        -------
        IngestReport
            Summary of work done.
        """
        path = Path(path)
        start = time.monotonic()

        markdown = to_markdown(path)
        doc_hash = _document_hash(markdown)
        doc_id = document_id or _document_id_from_path(path)

        report = IngestReport(
            source_path=str(path),
            document_id=doc_id,
            document_hash=doc_hash,
            chunks_committed=0,
        )

        # Re-ingest detection (only if manifest tracking is enabled)
        if self._manifest is not None and not force:
            if self._manifest.is_unchanged(doc_id, doc_hash):
                report.status = "unchanged"
                report.notes.append("Document hash matches prior ingest; skipped.")
                entry = self._manifest.lookup(doc_id)
                if entry is not None:
                    report.frame_ids = list(entry.current_frame_ids)
                report.duration_s = time.monotonic() - start
                return report

        # Chunk
        chunks = chunk_markdown(
            markdown,
            target_tokens=self._target_tokens,
            min_tokens=self._min_tokens,
            max_tokens=self._max_tokens,
        )

        if not chunks:
            report.notes.append("No chunks produced (empty document?)")
            report.duration_s = time.monotonic() - start
            return report

        # Note prior state for supersession reporting
        is_update = False
        if self._manifest is not None:
            prior_entry = self._manifest.lookup(doc_id)
            is_update = prior_entry is not None and prior_entry.current_hash != doc_hash

        # Commit chunks
        base_meta: dict[str, Any] = {
            "document_id": doc_id,
            "document_hash": doc_hash,
            "source_path": str(path),
            "source_format": path.suffix.lower().lstrip("."),
            "ingested_at": int(time.time()),
        }
        if extra_metadata:
            base_meta.update(extra_metadata)

        for chunk in chunks:
            meta = {
                **base_meta,
                "section_index": chunk.section_index,
                "chunk_index": chunk.chunk_index,
                "heading_path": chunk.heading_path,
                "token_count": chunk.token_count,
            }
            import json as _json
            # stored verbatim, embedded as prose (chunker.embedding_text)
            emb = self._store.encode(embedding_text(chunk.content))
            meta_json = _json.dumps(meta) if meta else "{}"
            frame_id = self._store.put(chunk.content.encode("utf-8"), emb, metadata=meta_json,
                                       occurred_at=occurred_at)
            report.frame_ids.append(frame_id)
            report.chunks_committed += 1

        # Update manifest
        if self._manifest is not None:
            self._manifest.record_ingest(
                document_id=doc_id,
                document_hash=doc_hash,
                frame_ids=report.frame_ids,
                source_path=str(path),
            )

            if is_update:
                updated_entry = self._manifest.lookup(doc_id)
                if updated_entry and updated_entry.history:
                    report.superseded_frame_ids = list(
                        updated_entry.history[-1].get("frame_ids", [])
                    )
                report.status = "updated"
                report.notes.append(
                    f"Document changed; superseded {len(report.superseded_frame_ids)} prior chunks."
                )
            else:
                report.status = "ingested"
        else:
            report.status = "ingested"

        report.duration_s = time.monotonic() - start
        return report

    def ingest_text(
        self,
        content: str,
        document_id: str = "paste",
        filename: str = "paste.md",
        extra_metadata: Optional[dict[str, Any]] = None,
        force: bool = False,
        occurred_at: Optional[int] = None,
    ) -> IngestReport:
        """Ingest raw text content (no file on disk).

        Useful for paste-from-clipboard and API-submitted text. The
        content is treated as markdown and chunked directly.

        Parameters
        ----------
        content : str
            The text to ingest.
        document_id : str
            Document identifier for manifest tracking.
        filename : str
            Virtual filename (used for source_format detection).
        extra_metadata : Optional[dict]
            Additional per-chunk metadata.
        force : bool
            Re-commit even if unchanged.
        """
        start = time.monotonic()
        doc_hash = _document_hash(content)

        report = IngestReport(
            source_path=filename,
            document_id=document_id,
            document_hash=doc_hash,
            chunks_committed=0,
        )

        # Re-ingest detection
        if self._manifest is not None and not force:
            if self._manifest.is_unchanged(document_id, doc_hash):
                report.status = "unchanged"
                report.notes.append("Content hash matches prior ingest; skipped.")
                entry = self._manifest.lookup(document_id)
                if entry is not None:
                    report.frame_ids = list(entry.current_frame_ids)
                report.duration_s = time.monotonic() - start
                return report

        # Chunk
        chunks = chunk_markdown(
            content,
            target_tokens=self._target_tokens,
            min_tokens=self._min_tokens,
            max_tokens=self._max_tokens,
        )

        if not chunks:
            report.notes.append("No chunks produced (empty content?)")
            report.duration_s = time.monotonic() - start
            return report

        is_update = False
        if self._manifest is not None:
            prior_entry = self._manifest.lookup(document_id)
            is_update = prior_entry is not None and prior_entry.current_hash != doc_hash

        # Commit
        suffix = Path(filename).suffix.lower().lstrip(".")
        base_meta: dict[str, Any] = {
            "document_id": document_id,
            "document_hash": doc_hash,
            "source_path": filename,
            "source_format": suffix or "md",
            "ingested_at": int(time.time()),
        }
        if extra_metadata:
            base_meta.update(extra_metadata)

        for chunk in chunks:
            meta = {
                **base_meta,
                "section_index": chunk.section_index,
                "chunk_index": chunk.chunk_index,
                "heading_path": chunk.heading_path,
                "token_count": chunk.token_count,
            }
            import json as _json
            # stored verbatim, embedded as prose (chunker.embedding_text)
            emb = self._store.encode(embedding_text(chunk.content))
            meta_json = _json.dumps(meta) if meta else "{}"
            frame_id = self._store.put(chunk.content.encode("utf-8"), emb, metadata=meta_json,
                                       occurred_at=occurred_at)
            report.frame_ids.append(frame_id)
            report.chunks_committed += 1

        if self._manifest is not None:
            self._manifest.record_ingest(
                document_id=document_id,
                document_hash=doc_hash,
                frame_ids=report.frame_ids,
                source_path=filename,
            )
            if is_update:
                updated_entry = self._manifest.lookup(document_id)
                if updated_entry and updated_entry.history:
                    report.superseded_frame_ids = list(
                        updated_entry.history[-1].get("frame_ids", [])
                    )
                report.status = "updated"
            else:
                report.status = "ingested"
        else:
            report.status = "ingested"

        report.duration_s = time.monotonic() - start
        return report

    def ingest_dir(
        self,
        root: Path | str,
        glob: str = "**/*.md",
        priority_order: Optional[list[str]] = None,
        document_id_strategy: str = "rel_path",
        extra_metadata: Optional[dict[str, Any]] = None,
        force: bool = False,
        on_progress: Optional[Any] = None,
    ) -> BulkIngestReport:
        """Bulk-ingest a directory tree.

        Parameters
        ----------
        root : Path
            Directory to walk.
        glob : str
            Glob pattern relative to ``root`` (default: ``"**/*.md"``).
        priority_order : Optional[list[str]]
            Top-level subdirectory names in the order they should be
            ingested. Files in directories not in this list are ingested
            after the priority groups. If ``None``, files are ingested
            in lexicographic order.
        document_id_strategy : str
            How to compute document_id from each path:
            - ``"rel_path"`` (default): path relative to ``root``.
            - ``"name"``: just the filename.
        extra_metadata : Optional[dict]
            Extra metadata applied to every chunk.
        force : bool
            Pass through to :meth:`ingest_file`.
        on_progress : Optional[Callable[[int, int, IngestReport], None]]
            Called as ``on_progress(i, total, report)`` after each file.
        """
        root = Path(root)
        if not root.exists():
            raise FileNotFoundError(f"Directory not found: {root}")

        # Collect all matching files
        all_files = sorted(root.glob(glob))

        # Apply priority ordering
        if priority_order:
            files: list[Path] = []
            seen: set[Path] = set()
            for prefix in priority_order:
                pdir = root / prefix
                for p in all_files:
                    if pdir in p.parents and p not in seen:
                        files.append(p)
                        seen.add(p)
            for p in all_files:
                if p not in seen:
                    files.append(p)
        else:
            files = list(all_files)

        report = BulkIngestReport(files_seen=len(files))
        start = time.monotonic()

        for i, src in enumerate(files, 1):
            if document_id_strategy == "rel_path":
                doc_id = str(src.relative_to(root)).replace("\\", "/")
            else:
                doc_id = src.name

            try:
                file_report = self.ingest_file(
                    src,
                    document_id=doc_id,
                    extra_metadata=extra_metadata,
                    force=force,
                )
            except Exception as exc:
                report.files_failed += 1
                report.failures.append((str(src), f"{type(exc).__name__}: {exc}"))
                if on_progress:
                    on_progress(i, len(files), None)
                continue

            report.per_file.append(file_report)
            report.chunks_committed += file_report.chunks_committed
            report.chunks_superseded += len(file_report.superseded_frame_ids)
            if file_report.status == "unchanged":
                report.files_unchanged += 1
            elif file_report.status == "updated":
                report.files_updated += 1
                report.files_ingested += 1
            else:
                report.files_ingested += 1

            if on_progress:
                on_progress(i, len(files), file_report)

        report.duration_s = time.monotonic() - start
        return report
