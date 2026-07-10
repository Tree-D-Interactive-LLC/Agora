"""Agora MCP Server — a research reinforcement memory, as agent-callable tools.

Exposes the Agora belief vocabulary over MCP so any agent (Claude Code, a
subagent, an autonomous loop) can contribute to and read from a shared,
attributed, contradiction-aware, evidence-cited commons — the memory that
"can't lie to itself."

Usage:
    python -m agora_mcp.server --store path/to/commons.sfg --agent researcher
    python -m agora_mcp.server                 # opens/creates ./agora_commons.sfg

The `--agent` id stamps every belief this server asserts, so a multi-agent
setup runs one server per agent (or passes `agent=` per call).
"""
from __future__ import annotations

import argparse
import os
import os.path as _op
import sys
import threading
import time
from pathlib import Path
from typing import Optional

# ---- engine DLL bootstrap (GPU wheel) + agora import -------------------- #
for _v in ("v13.1", "v12.0"):
    for _s in ("bin", r"bin\x64"):
        _p = rf"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{_v}\{_s}"
        if os.path.isdir(_p):
            try:
                os.add_dll_directory(_p)
            except OSError:
                pass
try:
    import onnxruntime  # noqa: F401
    os.add_dll_directory(_op.join(_op.dirname(onnxruntime.__file__), "capi"))
except Exception:
    pass

from agora import Agora, Gardener  # noqa: E402
from mcp.server.fastmcp import FastMCP  # noqa: E402


mcp = FastMCP("agora", instructions=(
    "Agora — a research reinforcement memory shared across agents and sessions. "
    "Unlike a plain vector store, every belief here carries its AUTHOR, beliefs "
    "that conflict are surfaced, any conclusion TRACES to the beliefs and source "
    "passages it rests on, and the whole record is tamper-evident.\n\n"
    "WORKFLOW: Before researching a subproblem, `consult` the commons — another "
    "agent (or a past session) may already have concluded it, with its derivation. "
    "When you reach a finding, `assert_belief` it — cite source passages with "
    "`cites` and link the prior beliefs it builds on with `derived_from`. If you "
    "disagree with an existing belief, assert your counter with `refutes=[its_id]` "
    "rather than overwriting — the disagreement is recorded, attributed, and "
    "surfaced. Use `ingest_source` to bring a document in as citable passages, and "
    "`find_evidence` to locate the passage that backs a claim. `why` shows any "
    "conclusion's full provenance; `report` renders it as a cited memo.\n\n"
    "This is for CONTESTED knowledge — research, diligence, analysis — where being "
    "wrong has consequences and it matters who concluded what, when, and on what basis."
))

_agora: Optional[Agora] = None
_agent_id: str = "agent"
_store_path: str = "agora_commons.sfg"
_warm: Optional[threading.Thread] = None
_warm_err: Optional[str] = None


def _warmup() -> None:
    global _agora, _warm_err
    try:
        t0 = time.time()
        print(f"[agora] opening commons {_store_path} …", file=sys.stderr, flush=True)
        _agora = Agora(_store_path)
        _agora.store.encode("warmup")  # load the encoder now, not on first call
        n = len(_agora.belief_ids())
        print(f"[agora] ready: {n} beliefs, agent={_agent_id!r} ({time.time()-t0:.1f}s)",
              file=sys.stderr, flush=True)
    except Exception as e:
        _warm_err = str(e)
        print(f"[agora] warmup FAILED: {e}", file=sys.stderr, flush=True)


def _a() -> Agora:
    global _warm, _warm_err
    if _warm is not None and _warm.is_alive():
        _warm.join()
    if _warm_err:
        raise RuntimeError(f"commons failed to open: {_warm_err}")
    if _agora is None:
        raise RuntimeError("commons not initialized")
    return _agora


# ====================================================================== #
# Write — contribute to the commons
# ====================================================================== #

@mcp.tool()
def assert_belief(
    claim: str,
    derived_from: Optional[list[str]] = None,
    cites: Optional[list[str]] = None,
    refutes: Optional[list[str]] = None,
    supports: Optional[list[str]] = None,
    confidence: float = 1.0,
    agent: Optional[str] = None,
) -> dict:
    """Commit a research finding as an attributed belief.

    Link what it builds on: `derived_from` (prior beliefs), `cites` (source
    passage ids from ingest_source/find_evidence), `refutes`/`supports` (other
    beliefs). Returns the belief id and any COLLISIONS — existing beliefs from
    other agents that landed in the same semantic region (you were introduced by
    the geometry, not by messaging). If a collision is something you disagree
    with, assert a counter with refutes=[its id]."""
    ops = _a()
    bid, cols = ops.assert_belief(
        agent or _agent_id, claim,
        derived_from=derived_from, cites=cites, refutes=refutes,
        supports=supports, confidence=confidence,
    )
    # frame-log appends are durable in normal mode; the .gidx sidecar rebuilds
    # from the log on reopen, so no explicit flush is needed for persistence.
    return {
        "belief_id": bid,
        "collisions": [
            {"other_agent": c.other_agent, "other_id": c.other_id,
             "other_claim": c.other_claim, "cosine": round(c.cosine, 3)}
            for c in cols
        ],
    }


@mcp.tool()
def ingest_source(content: str, title: str, uri: Optional[str] = None) -> dict:
    """Bring a document into the commons as citable source passages.

    `content` is markdown text; it's chunked by section. Returns the document
    id and the chunk ids — pass those to assert_belief(cites=[...]) or read them
    back with find_evidence. Sources are evidence, distinct from beliefs: they
    never appear in consult() results, only as the passages beliefs cite."""
    ops = _a()
    doc = ops.ingest_source(content, title=title, uri=uri)
    # frame-log appends are durable in normal mode; the .gidx sidecar rebuilds
    # from the log on reopen, so no explicit flush is needed for persistence.
    return {"document_id": doc.doc_id, "title": doc.doc_title,
            "n_chunks": doc.n_chunks, "chunk_ids": doc.chunk_ids, "status": doc.status}


@mcp.tool()
def cite(belief_id: str, chunk_id: str, strength: float = 1.0) -> dict:
    """Attach evidence to an existing belief: it `cites` a source passage."""
    ops = _a()
    ops.cite(belief_id, chunk_id, strength)
    # frame-log appends are durable in normal mode; the .gidx sidecar rebuilds
    # from the log on reopen, so no explicit flush is needed for persistence.
    return {"ok": True, "belief_id": belief_id, "chunk_id": chunk_id}


# ====================================================================== #
# Read — orient before working
# ====================================================================== #

@mcp.tool()
def consult(context: str, k: int = 8, tau: float = 0.45,
            exclude_self: bool = False) -> dict:
    """What does the commons already know near this subproblem? Call this BEFORE
    re-deriving something — a past session or another agent may have concluded it.

    Returns beliefs only (not raw source chunks), ranked by relevance, each with
    its author. `exclude_self` drops your own agent's beliefs (see only others'
    work)."""
    ops = _a()
    bs = ops.consult(context, k=k, tau=tau,
                     exclude_agent=(_agent_id if exclude_self else None))
    return {"beliefs": [
        {"id": b.id, "agent": b.agent, "claim": b.claim,
         "confidence": b.confidence, "relevance": round(b.score, 3)} for b in bs
    ]}


@mcp.tool()
def find_evidence(claim: str, k: int = 6, tau: float = 0.50) -> dict:
    """Find source passages that could support (or contradict) a claim.

    Returns citable chunk ids with the passage text — the 'show me the passage'
    affordance. Pass a returned id to assert_belief(cites=[...]) or cite()."""
    ops = _a()
    ss = ops.evidence_for(claim, k=k, tau=tau)
    return {"passages": [
        {"chunk_id": s.id, "doc_title": s.doc_title,
         "section": s.heading_path[-1] if s.heading_path else "",
         "passage": s.passage, "relevance": round(s.score, 3)} for s in ss
    ]}


@mcp.tool()
def why(belief_id: str) -> dict:
    """Trace a conclusion's full provenance: the beliefs it derives from (across
    all agents) and the source passages at the leaves. This is the audit trail —
    'what is this built on, and who established each step.'"""
    ops = _a()
    prov = ops.why(belief_id)
    if prov is None:
        return {"error": f"belief {belief_id} not found"}

    def ser(p) -> dict:
        return {
            "id": p.belief.id, "agent": p.belief.agent, "claim": p.belief.claim,
            "derived_from": [ser(c) for c in p.derived_from],
            "cites": [{"chunk_id": s.id, "doc_title": s.doc_title,
                       "section": s.heading_path[-1] if s.heading_path else "",
                       "passage": s.passage[:240]} for s in p.cites],
        }
    return ser(prov)


@mcp.tool()
def disagreements() -> dict:
    """Every open, judged conflict in the commons (refutes edges), attributed —
    the contradiction inbox. Where the swarm/sessions disagree and haven't resolved."""
    ops = _a()
    return {"disagreements": [
        {"by_agent": d.by_agent, "refutes_agent": d.to_agent,
         "counter_claim": d.from_claim, "counter_id": d.from_id,
         "target_claim": d.to_claim, "target_id": d.to_id}
        for d in ops.disagreements()
    ]}


@mcp.tool()
def temperature(context: str) -> dict:
    """Is the commons converging or fragmenting on a topic? Coherence + a reading
    (converging / contested / fragmenting) over the beliefs near `context`."""
    return _a().temperature(context)


@mcp.tool()
def report(belief_id: str, title: Optional[str] = None) -> dict:
    """Render a conclusion and its full provenance as a cited Markdown memo —
    reasoning tree, open disagreements it touches, numbered source references,
    and the chain-verification stamp. The shareable deliverable."""
    ops = _a()
    md = ops.report(belief_id, title=title)
    if not md:
        return {"error": f"belief {belief_id} not found"}
    return {"markdown": md}


@mcp.tool()
def verify() -> dict:
    """Re-verify the commons' tamper-evident chain. Returns validity + any
    failing frame ids. A clean pass means nothing in the record was altered."""
    ok, failing = _a().verify()
    return {"chain_valid": ok, "failing_frames": failing}


# ====================================================================== #
# Tend — keep the commons honest as it grows
# ====================================================================== #

@mcp.tool()
def tend() -> dict:
    """Run a maintenance pass — the 'State of the Commons' health report: open
    contradictions, stale evidence, duplicates, possible restatements, unsupported
    claims, and load-bearing beliefs. Advisory — it surfaces the worklist; act with
    `retire`/`resolve`. Run periodically so the memory compounds instead of rots."""
    g = Gardener(_a())
    r = g.survey()
    return {"report_markdown": g.render(r),
            "needs_attention": r.needs_attention,
            "open_contradictions": len(r.open_conflicts),
            "stale_evidence": len(r.stale_cited),
            "unsupported": len(r.unsupported),
            "duplicates": len(r.exact_duplicates),
            "load_bearing": len(r.load_bearing),
            "chain_valid": r.chain_valid}


@mcp.tool()
def retire(belief_id: str, reason: str = "") -> dict:
    """Soft-forget a belief (supersede) — removed from consult/search, kept in the
    record for audit. For stale, disproven, or redundant beliefs. Not a delete;
    the belief remains verifiable in the chain."""
    return Gardener(_a()).retire(belief_id, reason)


@mcp.tool()
def resolve(keep_id: str, retire_id: str, reason: str = "") -> dict:
    """Resolve a contradiction: keep one belief, retire (supersede) the other. Both
    stay auditable; only the retired one leaves the live surface and the inbox."""
    return Gardener(_a()).resolve(keep_id, retire_id, reason)


def main() -> None:
    global _agent_id, _store_path, _warm
    ap = argparse.ArgumentParser(description="Agora MCP server")
    ap.add_argument("--store", default="agora_commons.sfg",
                    help="path to the commons .sfg (created if absent)")
    ap.add_argument("--agent", default="agent",
                    help="agent id stamped on beliefs this server asserts")
    args = ap.parse_args()
    _store_path = args.store
    _agent_id = args.agent
    _warm = threading.Thread(target=_warmup, daemon=True)
    _warm.start()
    mcp.run()  # stdio transport


if __name__ == "__main__":
    main()
