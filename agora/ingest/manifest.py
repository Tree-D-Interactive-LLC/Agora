"""Ingest manifest: tracks document_id -> frame_ids and supersession history.

The substrate (.sfg) is the source of truth for *content*. The manifest
sidecar is the source of truth for *which chunks are current vs superseded*
on a per-document basis.

Stored alongside the substrate as ``<store_path>.manifest.json``:

    {
      "version": 1,
      "model_id": "BAAI/bge-base-en-v1.5",
      "documents": {
        "policies/data-retention.md": {
          "current_hash": "<sha256>",
          "current_frame_ids": ["<frame-id>", ...],
          "ingested_at": <epoch>,
          "source_path": "...",
          "history": [
            {
              "hash": "<sha256>",
              "frame_ids": [...],
              "superseded_at": <epoch>
            }
          ]
        }
      }
    }

If the manifest is missing, a fresh one is initialized; the substrate still
works (search returns whatever is in the substrate). The manifest's purpose
is re-ingest detection and supersession filtering.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional


MANIFEST_VERSION = 1


@dataclass
class DocumentEntry:
    current_hash: str
    current_frame_ids: list[str] = field(default_factory=list)
    ingested_at: int = 0
    source_path: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class IngestManifest:
    """In-memory representation of the sidecar manifest."""

    version: int = MANIFEST_VERSION
    model_id: str = ""
    documents: dict[str, DocumentEntry] = field(default_factory=dict)

    # ------------------------------------------------------------------ #
    # Load / save
    # ------------------------------------------------------------------ #

    @classmethod
    def path_for(cls, store_path: Path | str) -> Path:
        """Return the manifest path for a given substrate path."""
        return Path(str(store_path) + ".manifest.json")

    @classmethod
    def load_or_init(cls, store_path: Path | str, model_id: str) -> "IngestManifest":
        """Load the manifest from disk, or return a fresh one.

        Also checks for legacy ``.kbmanifest.json`` sidecar and migrates
        transparently if found.
        """
        p = cls.path_for(store_path)

        # Check for legacy kbmanifest.json
        if not p.exists():
            legacy = Path(str(store_path) + ".kbmanifest.json")
            if legacy.exists():
                p = legacy

        if not p.exists():
            return cls(model_id=model_id)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls(model_id=model_id)

        m = cls(
            version=data.get("version", MANIFEST_VERSION),
            model_id=data.get("model_id", model_id),
        )
        for doc_id, entry in data.get("documents", {}).items():
            m.documents[doc_id] = DocumentEntry(
                current_hash=entry.get("current_hash", ""),
                current_frame_ids=list(entry.get("current_frame_ids", [])),
                ingested_at=int(entry.get("ingested_at", 0)),
                source_path=entry.get("source_path", ""),
                history=list(entry.get("history", [])),
            )
        return m

    def save(self, store_path: Path | str) -> None:
        """Write the manifest to disk atomically."""
        p = self.path_for(store_path)
        tmp = p.with_suffix(p.suffix + ".tmp")
        data = {
            "version": self.version,
            "model_id": self.model_id,
            "documents": {
                doc_id: asdict(entry) for doc_id, entry in self.documents.items()
            },
        }
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(p)

    # ------------------------------------------------------------------ #
    # Operations
    # ------------------------------------------------------------------ #

    def lookup(self, document_id: str) -> Optional[DocumentEntry]:
        return self.documents.get(document_id)

    def is_unchanged(self, document_id: str, document_hash: str) -> bool:
        """True if the document was previously ingested with this exact hash."""
        entry = self.documents.get(document_id)
        return entry is not None and entry.current_hash == document_hash

    def record_ingest(
        self,
        document_id: str,
        document_hash: str,
        frame_ids: list[str],
        source_path: str = "",
    ) -> Optional[DocumentEntry]:
        """Record a fresh ingest of a document.

        If the document was previously ingested, its prior current state
        is pushed to ``history`` and the new state replaces it. The pushed
        history entry is returned so the caller can act on the superseded
        frame_ids (e.g. log them, invalidate caches).
        """
        now = int(time.time())
        prior = self.documents.get(document_id)
        history_entry: Optional[DocumentEntry] = None
        if prior is not None and prior.current_hash != document_hash:
            history_entry = prior  # snapshot before mutation
            prior.history.append({
                "hash": prior.current_hash,
                "frame_ids": list(prior.current_frame_ids),
                "superseded_at": now,
            })
            prior.current_hash = document_hash
            prior.current_frame_ids = list(frame_ids)
            prior.ingested_at = now
            prior.source_path = source_path or prior.source_path
        elif prior is None:
            self.documents[document_id] = DocumentEntry(
                current_hash=document_hash,
                current_frame_ids=list(frame_ids),
                ingested_at=now,
                source_path=source_path,
            )
        # If hashes match, no-op; caller should have detected this and skipped
        return history_entry

    def superseded_frame_ids(self) -> set[str]:
        """All frame_ids that are no longer current (across all documents)."""
        result: set[str] = set()
        for entry in self.documents.values():
            for h in entry.history:
                result.update(h.get("frame_ids", []))
        return result

    def current_frame_ids(self) -> set[str]:
        """All frame_ids that are current (across all documents)."""
        result: set[str] = set()
        for entry in self.documents.values():
            result.update(entry.current_frame_ids)
        return result

    def document_count(self) -> int:
        return len(self.documents)

    def total_chunks(self) -> int:
        return sum(len(e.current_frame_ids) for e in self.documents.values())

    def total_superseded_chunks(self) -> int:
        return sum(
            sum(len(h.get("frame_ids", [])) for h in e.history)
            for e in self.documents.values()
        )
