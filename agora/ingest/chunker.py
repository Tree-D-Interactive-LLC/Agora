"""Heading-aware markdown chunker.

Produces chunks that respect document structure:
- Heading hierarchy is preserved (chunks carry their heading path)
- Code blocks are kept whole (never split mid-block)
- Tables stay together
- Lists at the start of a chunk are preserved as a unit when possible
- Chunks aim for a target token range, but never split across H1/H2 boundaries

The chunker treats heading boundaries as *hard* split points and
paragraph boundaries within a section as *soft* split points used to
land near the target chunk size. A code block or table that exceeds
the target size is emitted as one oversized chunk rather than mangled.

Token counting uses a fast approximation (whitespace-split). For
target sizes in the 200-500 range, this is within ~10-15% of what a
sentence-transformers tokenizer would produce, which is more than
adequate for chunk sizing decisions. Exact token counts are not the
goal; semantic coherence is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


# Defaults tuned for sentence-transformers models (bge-small/base/large).
# Embeddings degrade meaningfully below ~50 tokens; semantic blur sets in
# above ~600 tokens for most models. Target 200-500 with hard cap at 700.
DEFAULT_TARGET_TOKENS: int = 350
DEFAULT_MIN_TOKENS: int = 80
DEFAULT_MAX_TOKENS: int = 700


@dataclass
class Chunk:
    """A chunk of a markdown document, ready for embedding and ingestion.

    Attributes
    ----------
    content : str
        The chunk text. Heading line(s) prefix is included verbatim from
        the source so the chunk carries its section context; the encoder is
        given `embedding_text(content)`, the same words without the markup.
    heading_path : list[str]
        The hierarchy of headings under which this chunk lives, from
        H1 down. Empty if the chunk is from un-sectioned content.
    section_index : int
        Index of the section (defined by H1/H2 boundaries) within the
        document, starting at 0.
    chunk_index : int
        Index of the chunk within its section, starting at 0.
    token_count : int
        Approximate token count (whitespace-split).
    metadata : dict
        Caller-populated metadata (document_id, source_uri, etc.).
    """

    content: str
    heading_path: list[str] = field(default_factory=list)
    section_index: int = 0
    chunk_index: int = 0
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text for the encoder: natural language only
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"^\s*(```|~~~)")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")
_HRULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
_LIST_MARK = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?:\[[ xX]\]\s+)?")
_QUOTE_MARK = re.compile(r"^\s*(?:>\s?)+")
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_EMPHASIS = re.compile(r"(\*{1,3}|~~|`+)")


def embedding_text(content: str) -> str:
    """The text of a chunk as the encoder should see it: its words, without
    the markup.

    A chunk is stored verbatim (headings, fences, tables and all) so it can be
    quoted and re-rendered. It is not embedded verbatim. A semantic model
    scores formatting as content, so chunks that share structure look alike
    whatever they say, which raises the store's background similarity and
    blurs every threshold scaled against it. Headings are kept as words — the
    section a passage sits under is context a reader would use — and only the
    markers are dropped: heading hashes, list and quote markers, code fences,
    table pipes and rules, link targets, HTML tags, emphasis characters.

    Content that is not prose to begin with (a stack trace, a diff) stays what
    it is; this removes markup, it does not paraphrase. Falls back to the
    original text if nothing is left.
    """
    lines = []
    for raw in content.splitlines():
        if _FENCE.match(raw) or _TABLE_RULE.match(raw) or _HRULE.match(raw):
            continue
        m = _HEADING.match(raw)
        if m:
            head = m.group(1).strip()
            if head:
                lines.append(head if head[-1] in ".:!?" else head + ".")
            continue
        line = _QUOTE_MARK.sub("", raw)
        line = _LIST_MARK.sub("", line)
        line = _IMAGE.sub(r"\1", line)
        line = _LINK.sub(r"\1", line)
        line = _HTML_TAG.sub(" ", line)
        line = _EMPHASIS.sub("", line)
        if "|" in line:
            line = line.replace("|", " ")
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return " ".join(lines) or content


# ---------------------------------------------------------------------------
# Tokenization (approximate; whitespace-split)
# ---------------------------------------------------------------------------


def _approx_token_count(text: str) -> int:
    """Whitespace-split token count. Fast, ~10-15% off sentence-transformers."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Block parsing
# ---------------------------------------------------------------------------

# A "block" is a heading, paragraph, code fence, table, or list group.
# Blocks are the atomic units the chunker assembles into chunks.

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_CODE_FENCE_RE = re.compile(r"^```")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_LIST_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+")


@dataclass
class _Block:
    kind: str  # "heading" | "paragraph" | "code" | "table" | "list"
    level: int  # heading level (1-6); 0 for non-headings
    text: str  # full block text including any prefix/fence


def _parse_blocks(markdown: str) -> list[_Block]:
    """Split markdown into atomic blocks suitable for chunk assembly."""
    lines = markdown.splitlines()
    blocks: list[_Block] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]

        # Empty lines are separators; skip
        if not line.strip():
            i += 1
            continue

        # Heading
        m = _HEADING_RE.match(line)
        if m:
            blocks.append(_Block(kind="heading", level=len(m.group(1)), text=line))
            i += 1
            continue

        # Code fence (```)
        if _CODE_FENCE_RE.match(line):
            start = i
            i += 1
            while i < n and not _CODE_FENCE_RE.match(lines[i]):
                i += 1
            if i < n:
                i += 1  # consume closing fence
            blocks.append(_Block(kind="code", level=0, text="\n".join(lines[start:i])))
            continue

        # Table (run of lines all matching | ... | pattern)
        if _TABLE_LINE_RE.match(line):
            start = i
            while i < n and _TABLE_LINE_RE.match(lines[i]):
                i += 1
            blocks.append(_Block(kind="table", level=0, text="\n".join(lines[start:i])))
            continue

        # List (run of consecutive list-item lines + their indented continuations)
        if _LIST_LINE_RE.match(line):
            start = i
            while i < n:
                nxt = lines[i]
                if not nxt.strip():
                    # Look ahead: blank line ends list only if next non-blank
                    # isn't continuation/indented or another list item.
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j >= n or (
                        not _LIST_LINE_RE.match(lines[j])
                        and not lines[j].startswith((" ", "\t"))
                    ):
                        break
                    i = j
                    continue
                if not (
                    _LIST_LINE_RE.match(nxt) or nxt.startswith((" ", "\t"))
                ):
                    break
                i += 1
            blocks.append(_Block(kind="list", level=0, text="\n".join(lines[start:i])))
            continue

        # Paragraph: run until blank line or special-block start
        start = i
        while i < n:
            nxt = lines[i]
            if not nxt.strip():
                break
            if (
                _HEADING_RE.match(nxt)
                or _CODE_FENCE_RE.match(nxt)
                or _TABLE_LINE_RE.match(nxt)
                or _LIST_LINE_RE.match(nxt)
            ):
                break
            i += 1
        blocks.append(_Block(kind="paragraph", level=0, text="\n".join(lines[start:i])))

    return blocks


# ---------------------------------------------------------------------------
# Chunk assembly
# ---------------------------------------------------------------------------


def chunk_markdown(
    markdown: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Chunk a markdown document into Chunks suitable for ingest.

    Rules
    -----
    1. Hard split on H1/H2 boundaries (these define sections).
    2. Within a section, accumulate blocks until reaching ``target_tokens``;
       emit a chunk at the next paragraph boundary.
    3. Code blocks and tables are atomic -- never split. If a single
       code/table block exceeds ``max_tokens``, it becomes one oversized
       chunk (no useful split exists).
    4. Each chunk carries the heading path of its section so the embedded
       text has section context, and so retrieval results can show the
       enclosing section.
    """
    blocks = _parse_blocks(markdown)
    chunks: list[Chunk] = []
    metadata = metadata or {}

    # Track heading path (H1..H6); when a heading is encountered, replace
    # at its level and clear deeper levels.
    heading_path: list[str] = []
    section_index = -1
    chunk_index = 0
    section_started = False

    # Buffer of blocks accumulated for the current chunk
    buf: list[_Block] = []
    buf_tokens = 0

    def heading_prefix() -> str:
        if not heading_path:
            return ""
        # Render H1..Hn headings as a header lines block at the chunk start
        # so the embedded text has section context.
        return "\n".join(
            f"{'#' * (i + 1)} {h}" for i, h in enumerate(heading_path)
        ) + "\n\n"

    def flush(reason: str = "boundary") -> None:
        nonlocal buf, buf_tokens, chunk_index
        if not buf:
            return
        body = "\n\n".join(b.text for b in buf).strip()
        if not body:
            buf = []
            buf_tokens = 0
            return
        content = heading_prefix() + body
        chunks.append(
            Chunk(
                content=content,
                heading_path=list(heading_path),
                section_index=max(section_index, 0),
                chunk_index=chunk_index,
                token_count=_approx_token_count(content),
                metadata=dict(metadata),
            )
        )
        chunk_index += 1
        buf = []
        buf_tokens = 0

    for block in blocks:
        if block.kind == "heading":
            level = block.level
            text = _HEADING_RE.match(block.text).group(2)

            # H1/H2 are section boundaries: hard flush
            if level <= 2:
                flush("section_boundary")
                chunk_index = 0
                section_index += 1
                section_started = True

            # Update heading path at this level; clear deeper
            if len(heading_path) >= level:
                heading_path = heading_path[: level - 1]
            heading_path.append(text)
            # Don't append the heading block to buf; the heading_prefix()
            # function emits the path at chunk start.
            continue

        # Non-heading content
        block_tokens = _approx_token_count(block.text)

        # Atomic block (code/table) larger than max -- emit alone
        if block.kind in ("code", "table") and block_tokens > max_tokens:
            flush("pre_oversized")
            buf = [block]
            buf_tokens = block_tokens
            flush("oversized_atomic")
            continue

        # Would adding this block exceed max? Flush first.
        if buf_tokens + block_tokens > max_tokens and buf:
            flush("max_tokens")

        buf.append(block)
        buf_tokens += block_tokens

        # Reached target and we're at a paragraph-friendly boundary?
        if buf_tokens >= target_tokens and block.kind in ("paragraph", "list", "table", "code"):
            flush("target_reached")

    flush("eof")

    # Merge the final chunk into the previous one if it's tiny -- avoids
    # orphaned trailing fragments. Skip if there's only one chunk.
    if len(chunks) >= 2 and chunks[-1].token_count < min_tokens:
        last = chunks.pop()
        prev = chunks[-1]
        # Strip the heading prefix off `last` to avoid duplication
        last_body = last.content
        prefix = heading_prefix() if last.heading_path == prev.heading_path else ""
        if prefix and last_body.startswith(prefix):
            last_body = last_body[len(prefix):]
        merged_content = prev.content.rstrip() + "\n\n" + last_body.lstrip()
        chunks[-1] = Chunk(
            content=merged_content,
            heading_path=prev.heading_path,
            section_index=prev.section_index,
            chunk_index=prev.chunk_index,
            token_count=_approx_token_count(merged_content),
            metadata=prev.metadata,
        )

    return chunks
