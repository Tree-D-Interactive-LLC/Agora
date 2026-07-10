"""Ingest pipeline (chunk → hash → commit) with self-driving staleness.

Four self-contained modules covering the ingest path Agora needs, so it ships as a
single project with no extra dependencies. Pure stdlib; the SERAPH store is passed
in, not imported.
"""
from .pipeline import IngestPipeline
from .manifest import IngestManifest
from .chunker import chunk_markdown
from .preprocess import to_markdown

__all__ = ["IngestPipeline", "IngestManifest", "chunk_markdown", "to_markdown"]
