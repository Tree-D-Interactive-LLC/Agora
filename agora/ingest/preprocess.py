"""Format-conversion shim: anything -> markdown.

The chunker downstream operates on markdown. Anything else (PDF, .docx,
.xlsx, .pptx, HTML, etc.) is converted at the boundary so the rest of
the pipeline stays format-agnostic.

Conversion uses Microsoft's ``markitdown`` package, which produces
markdown for most office and web formats. Markdown sources pass through
unchanged.
"""

from __future__ import annotations

from pathlib import Path


# Set of suffixes treated as "already markdown" -- pass through unchanged.
_PASS_THROUGH_SUFFIXES = {".md", ".markdown", ".mdx"}

# Set of suffixes treated as "plain text -- wrap as markdown without headings".
_PLAIN_TEXT_SUFFIXES = {".txt", ".log", ".rst"}  # rst gets minimal handling

_markitdown_instance = None


# Tried in order; first one that decodes cleanly wins.
_ENCODING_FALLBACKS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


def _read_text_robust(path: Path) -> str:
    """Read a text file with encoding-detection fallbacks.

    Most corpora have at least a few files authored in editors that
    silently produce cp1252 (Windows) or Latin-1 instead of strict UTF-8.
    Failing the entire ingest on one file is the wrong tradeoff; we try
    common encodings in order and fall back to ``errors='replace'`` only
    as a last resort (replacement characters embed cleanly into chunks).
    """
    raw = path.read_bytes()
    for enc in _ENCODING_FALLBACKS:
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    # Last resort: replace undecodable bytes with U+FFFD
    return raw.decode("utf-8", errors="replace")


def _get_markitdown():
    """Lazy-init the MarkItDown instance (it loads vision/audio plugins
    eagerly otherwise, which we don't want at module import time)."""
    global _markitdown_instance
    if _markitdown_instance is None:
        from markitdown import MarkItDown

        _markitdown_instance = MarkItDown()
    return _markitdown_instance


def to_markdown(path: Path) -> str:
    """Convert a file to markdown text.

    Parameters
    ----------
    path : Path
        Path to the source file. Format is detected from the suffix.

    Returns
    -------
    str
        Markdown content. For ``.md``/``.markdown`` files, the file is
        returned verbatim. For plain text, a minimally-formatted markdown
        wrapper is applied (no synthetic headings -- the chunker treats
        un-sectioned text as a single section). For all other formats,
        the file is converted via markitdown.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    RuntimeError
        If markitdown fails to convert the file.
    """
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: {path}")

    suffix = path.suffix.lower()

    if suffix in _PASS_THROUGH_SUFFIXES:
        return _read_text_robust(path)

    if suffix in _PLAIN_TEXT_SUFFIXES:
        return _read_text_robust(path)

    # All other formats go through markitdown
    md = _get_markitdown()
    try:
        result = md.convert(str(path))
    except Exception as exc:
        raise RuntimeError(f"markitdown failed to convert {path}: {exc}") from exc

    return result.text_content


def supported_suffixes() -> set[str]:
    """Return the set of file suffixes this preprocessor can handle.

    Note: markitdown supports additional formats not listed here
    (audio, images via OCR, etc.); this set documents the formats
    explicitly tested for ingest.
    """
    return _PASS_THROUGH_SUFFIXES | _PLAIN_TEXT_SUFFIXES | {
        ".pdf",
        ".docx",
        ".doc",
        ".xlsx",
        ".xls",
        ".pptx",
        ".ppt",
        ".html",
        ".htm",
        ".csv",
        ".json",
        ".xml",
        ".epub",
    }


def is_supported(path: Path) -> bool:
    """Check whether the file's suffix is in the supported set."""
    return path.suffix.lower() in supported_suffixes()
