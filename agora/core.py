"""Agora — an epistemic commons for agent swarms, over SERAPH.

A thin vocabulary on top of a single SeraphStore. Each *belief* is a frame:
its content is the claim, its embedding places it in a self-organizing
topic geometry, its metadata attributes it to an agent, and typed edges
(`derived_from`, `supports`, `refutes`) record how beliefs relate.

What the substrate gives us, and what this layer only *names*:

- **Coordination without messaging** — agents' beliefs on the same subject
  land in the same geometric region; `consult` surfaces another agent's
  work by proximity, never by address (semantic stigmergy).
- **Epistemic collisions** — when two agents commit into the same region,
  `assert_belief` flags it *at write time* (a local neighborhood check).
  The substrate says "you two are talking about the same thing"; the agents
  decide whether that's consensus, contradiction, or complement.
- **Cross-agent provenance** — `why` walks `derived_from` back through
  every agent to the primary observations.
- **A verifiable artifact** — `transcript` is the attributed belief graph;
  `verify` proves the whole collaboration's chain is intact.

v1 attribution is by metadata (`agent` field), queryable but not
watermark-folded. Evidence-grade per-agent signing needs the federated
(per-agent-store) model — noted, deferred.
"""
from __future__ import annotations

import json
import os
import os.path as _op
from dataclasses import dataclass, field
from typing import Optional


# --- engine DLL bootstrap (GPU wheel: CUDA + onnxruntime-gpu) ------------- #
def _load_engine_dlls() -> None:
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


_load_engine_dlls()
from seraph import SeraphStore, StoreConfig  # noqa: E402


REL_DERIVED_FROM = "derived_from"
REL_SUPPORTS = "supports"
REL_REFUTES = "refutes"
REL_CITES = "cites"  # belief -> source chunk (evidence)
_RELATIONS = (REL_DERIVED_FROM, REL_SUPPORTS, REL_REFUTES, REL_CITES)


@dataclass
class Belief:
    id: str
    agent: str
    claim: str
    confidence: float
    timestamp: int
    score: float = 0.0            # cosine to a query, when returned from consult
    kind: str = "belief"          # "belief" for Agora; work kinds for Ergon
    meta: dict = field(default_factory=dict)  # full frame metadata


@dataclass
class Collision:
    """Two agents deposited beliefs in the same semantic region."""
    belief_id: str
    other_id: str
    other_agent: str
    other_claim: str
    cosine: float


@dataclass
class Disagreement:
    """An agent-asserted `refutes` edge — a judged conflict."""
    by_agent: str
    from_id: str
    from_claim: str
    to_id: str
    to_claim: str
    to_agent: str


@dataclass
class Source:
    """A document chunk in the commons (kind="source")."""
    id: str
    doc_id: str
    doc_title: str
    heading_path: list
    chunk_index: int
    text: str            # as stored (chunker prepends the heading path for retrieval)
    passage: str = ""    # body only — heading lines stripped, for quoting
    score: float = 0.0   # cosine to a query, when returned from evidence_for


@dataclass
class SourceDoc:
    """An ingested document — a grouping of source chunks."""
    doc_id: str
    doc_title: str
    n_chunks: int
    status: str = "ingested"  # ingested | unchanged | updated
    chunk_ids: list = field(default_factory=list)


@dataclass
class Provenance:
    belief: Belief
    derived_from: list["Provenance"] = field(default_factory=list)
    supports: list[Belief] = field(default_factory=list)
    cites: list[Source] = field(default_factory=list)  # evidence leaves


class AgoraOps:
    """The Agora verbs, operating on an ALREADY-OPEN SeraphStore.

    This is the reusable core: the standalone `Agora` opens a store and
    delegates here, and the seraph-protocol `/agora/*` routes wrap the
    server's already-loaded `ctx.store` in one of these per request. It
    never opens or closes the store.
    """

    # Which metadata "kind"s count as beliefs (graph nodes), vs source chunks.
    # Subclasses (Ergon) override to admit their own work-record kinds.
    BELIEF_KINDS = {"belief"}

    def __init__(self, store, store_path=None, manifest=None) -> None:
        self.store = store
        self._store_path = store_path   # enables manifest-tracked ingest when set
        self._manifest = manifest

    def _ensure_relations(self) -> None:
        """Idempotently declare the belief-graph relations. WRITE path only.

        `store.declare_relation` appends a decl sentinel on every call, so we
        check `list_relations()` first and only declare the missing ones —
        never call this from a read path.
        """
        try:
            existing = {r.name for r in self.store.list_relations()}
        except Exception:
            existing = set()
        for name in _RELATIONS:
            if name not in existing:
                try:
                    self.store.declare_relation(name, 0)
                except Exception:
                    pass

    # -- membership ------------------------------------------------------ #
    def join(self, agent_id: str) -> "Agent":
        return Agent(self, agent_id)

    # -- frame helpers --------------------------------------------------- #
    def _belief(self, fid: str, score: float = 0.0) -> Optional[Belief]:
        f = self.store.get_frame(fid)
        if f is None:
            return None
        try:
            meta = json.loads(f.metadata_json or "{}")
        except json.JSONDecodeError:
            meta = {}
        # No `kind` → a structural frame (genesis/system/relation sentinel), not a
        # belief. Must NOT default to "belief" or those get counted / leak into reads.
        if meta.get("kind") not in self.BELIEF_KINDS:
            return None
        claim = bytes(f.content).decode("utf-8", "replace")
        return Belief(
            id=fid,
            agent=meta.get("agent", "?"),
            claim=claim,
            confidence=float(meta.get("confidence", 1.0)),
            timestamp=int(f.timestamp),
            score=score,
            kind=meta.get("kind", "belief"),
            meta=meta,
        )

    def belief_ids(self) -> list[str]:
        out = []
        for fid in self.store.frame_ids():
            if self._belief(fid) is not None:
                out.append(fid)
        return out

    def _source(self, fid: str, score: float = 0.0) -> Optional[Source]:
        f = self.store.get_frame(fid)
        if f is None:
            return None
        try:
            meta = json.loads(f.metadata_json or "{}")
        except json.JSONDecodeError:
            meta = {}
        if meta.get("kind") != "source":
            return None
        text = bytes(f.content).decode("utf-8", "replace")
        # Body for quoting: the chunker prefixes heading lines (# …) into the
        # embedded text for retrieval context; strip them for a clean citation.
        passage = "\n".join(
            ln for ln in text.splitlines() if not ln.lstrip().startswith("#")
        ).strip()
        return Source(
            id=fid,
            doc_id=meta.get("document_id", meta.get("doc_id", "?")),
            doc_title=meta.get("doc_title", meta.get("document_id", "")),
            heading_path=meta.get("heading_path", []) or [],
            chunk_index=int(meta.get("chunk_index", 0)),
            text=text, passage=passage, score=score,
        )

    def _search_frames(self, query: str, k: int, tau: float) -> list[tuple[str, float]]:
        """Retrieve the topical neighbourhood, over-fetched. Callers filter by
        `kind` — the commons holds beliefs AND (more numerous) source chunks in
        one geometry (sources_tier §5), so over-fetch before selecting one
        population."""
        emb = self.store.encode(query)
        fetch = min(200, max(k * 5, k + 40))
        return [(h.frame_id, h.score) for h in self.store.search(emb, fetch, tau)]

    def _is_superseded(self, fid: str) -> bool:
        from seraph import FrameStatus
        f = self.store.get_frame(fid)
        return f is not None and f.status == FrameStatus.Superseded

    # -- core verbs ------------------------------------------------------ #
    def assert_belief(
        self,
        agent: str,
        claim: str,
        derived_from: Optional[list[str]] = None,
        supports: Optional[list[str]] = None,
        refutes: Optional[list[str]] = None,
        cites: Optional[list[str]] = None,
        confidence: float = 1.0,
        collide_tau: float = 0.60,
        kind: str = "belief",
        meta: Optional[dict] = None,
        collide: bool = True,
    ) -> tuple[str, list[Collision]]:
        self._ensure_relations()  # write path — declare graph relations if missing
        emb = self.store.encode(claim)
        m = {"kind": kind, "agent": agent, "confidence": confidence}
        if meta:
            m.update(meta)
        bid = self.store.put_with_metadata(
            claim.encode("utf-8"), emb, json.dumps(m)
        )
        for d in derived_from or []:
            self.store.assert_relation(bid, d, REL_DERIVED_FROM, 1.0)
        for s in supports or []:
            self.store.assert_relation(bid, s, REL_SUPPORTS, 1.0)
        for r in refutes or []:
            self.store.assert_relation(bid, r, REL_REFUTES, 1.0)
        for cid in cites or []:
            self.store.assert_relation(bid, cid, REL_CITES, 1.0)
        collisions = self._collisions(bid, emb, agent, tau=collide_tau) if collide else []
        return bid, collisions

    def _collisions(
        self, bid: str, emb: list[float], agent: str, tau: float = 0.60, k: int = 8
    ) -> list[Collision]:
        hits = self.store.search(emb, k, tau)
        out: list[Collision] = []
        for h in hits:
            if h.frame_id == bid:
                continue
            other = self._belief(h.frame_id)
            if other is None or other.agent == agent:
                continue
            out.append(
                Collision(
                    belief_id=bid,
                    other_id=other.id,
                    other_agent=other.agent,
                    other_claim=other.claim,
                    cosine=h.score,
                )
            )
        return out

    def consult(
        self, context: str, k: int = 8, tau: float = 0.50, exclude_agent: Optional[str] = None
    ) -> list[Belief]:
        """What does the commons already know near this subproblem? Beliefs
        only — source chunks in the same geometry are filtered out."""
        out: list[Belief] = []
        for fid, score in self._search_frames(context, k, tau):
            b = self._belief(fid, score=score)
            if b is None:
                continue
            if exclude_agent is not None and b.agent == exclude_agent:
                continue
            out.append(b)
            if len(out) >= k:
                break
        return out

    def challenges(self, belief_id: str) -> tuple[list[Collision], list[Disagreement]]:
        """Geometric collision candidates + judged (refutes) conflicts."""
        b = self._belief(belief_id)
        if b is None:
            return [], []
        emb = self.store.encode(b.claim)
        collisions = self._collisions(belief_id, emb, b.agent, tau=0.55)
        judged: list[Disagreement] = []
        for hit in self.store.structural_neighbors(belief_id, [REL_REFUTES], "both"):
            other = self._belief(hit.frame_id)
            if other is None:
                continue
            judged.append(
                Disagreement(
                    by_agent=other.agent,
                    from_id=other.id,
                    from_claim=other.claim,
                    to_id=belief_id,
                    to_claim=b.claim,
                    to_agent=b.agent,
                )
            )
        return collisions, judged

    def why(self, belief_id: str, _depth: int = 0, _seen: Optional[set] = None) -> Optional[Provenance]:
        """Walk the derivation graph across all agents."""
        if _seen is None:
            _seen = set()
        if belief_id in _seen or _depth > 12:
            return None
        _seen.add(belief_id)
        b = self._belief(belief_id)
        if b is None:
            return None
        prov = Provenance(belief=b)
        for hit in self.store.structural_neighbors(belief_id, [REL_DERIVED_FROM], "outgoing"):
            child = self.why(hit.frame_id, _depth + 1, _seen)
            if child is not None:
                prov.derived_from.append(child)
        for hit in self.store.structural_neighbors(belief_id, [REL_SUPPORTS], "outgoing"):
            sb = self._belief(hit.frame_id)
            if sb is not None:
                prov.supports.append(sb)
        for hit in self.store.structural_neighbors(belief_id, [REL_CITES], "outgoing"):
            s = self._source(hit.frame_id)
            if s is not None:
                prov.cites.append(s)  # evidence leaf — a quotable passage
        return prov

    def disagreements(self) -> list[Disagreement]:
        """Every judged (refutes-edge) conflict in the commons."""
        out: list[Disagreement] = []
        for bid in self.belief_ids():
            b = self._belief(bid)
            if b is None or self._is_superseded(bid):
                continue  # a retired side leaves the live inbox (stays in audit)
            for hit in self.store.structural_neighbors(bid, [REL_REFUTES], "outgoing"):
                target = self._belief(hit.frame_id)
                if target is None or self._is_superseded(hit.frame_id):
                    continue
                out.append(
                    Disagreement(
                        by_agent=b.agent,
                        from_id=b.id,
                        from_claim=b.claim,
                        to_id=target.id,
                        to_claim=target.claim,
                        to_agent=target.agent,
                    )
                )
        return out

    def temperature(self, context: str, k: int = 10, tau: float = 0.45) -> dict:
        """Is the swarm converging or fragmenting on this topic?

        Coherence = mean pairwise cosine among the beliefs in the region.
        High + many agents = consensus forming; low = live disagreement.
        """
        beliefs = self.consult(context, k=k, tau=tau)
        if len(beliefs) < 2:
            return {"n_beliefs": len(beliefs), "n_agents": len({b.agent for b in beliefs}),
                    "coherence": None, "reading": "sparse"}
        embs = [self.store.encode(b.claim) for b in beliefs]

        def _cos(a, c):
            import math
            dot = sum(x * y for x, y in zip(a, c))
            na = math.sqrt(sum(x * x for x in a)) or 1.0
            nc = math.sqrt(sum(y * y for y in c)) or 1.0
            return dot / (na * nc)

        sims = [_cos(embs[i], embs[j]) for i in range(len(embs)) for j in range(i + 1, len(embs))]
        coh = sum(sims) / len(sims)
        agents = {b.agent for b in beliefs}
        reading = "converging" if coh >= 0.70 else "contested" if coh >= 0.55 else "fragmenting"
        return {"n_beliefs": len(beliefs), "n_agents": len(agents),
                "coherence": round(coh, 3), "reading": reading}

    # -- deliverables ---------------------------------------------------- #
    def transcript(self) -> dict:
        """The attributed belief graph: nodes + typed edges."""
        nodes = []
        edges = []
        for bid in self.belief_ids():
            b = self._belief(bid)
            if b is None:
                continue
            nodes.append({"id": b.id, "agent": b.agent, "claim": b.claim,
                          "confidence": b.confidence, "timestamp": b.timestamp})
            for rel in _RELATIONS:
                for hit in self.store.structural_neighbors(bid, [rel], "outgoing"):
                    edges.append({"from": bid, "to": hit.frame_id, "rel": rel})
        sources = []
        for d in self.documents():
            for cid in d.chunk_ids:
                s = self._source(cid)
                if s is not None:
                    sources.append({
                        "id": s.id, "doc_title": s.doc_title,
                        "heading": s.heading_path[-1] if s.heading_path else "",
                        "passage": s.passage})
        ok, failing = self.store.verify()
        return {"beliefs": nodes, "sources": sources, "edges": edges,
                "chain_valid": ok, "failing_frames": failing}

    def verify(self) -> tuple[bool, list[str]]:
        return self.store.verify()

    # -- sources tier ---------------------------------------------------- #
    def ingest_source(
        self,
        content,
        *,
        title: str,
        uri: Optional[str] = None,
        is_text: bool = True,
        document_id: Optional[str] = None,
    ) -> SourceDoc:
        """Ingest a document into the commons as `source` chunks (kind="source").

        Wraps the vendored `agora.ingest.IngestPipeline`: convert → chunk →
        commit each chunk with kind + doc metadata. `is_text=True` treats
        `content` as markdown text; `False` treats it as a file path (needs
        markitdown for non-markdown formats)."""
        self._ensure_relations()
        from .ingest import IngestPipeline

        # Manifest tracking (when a store path is known) makes re-ingest of a
        # revised document supersede its prior chunks — which self-drives
        # stale_citations() for any belief that cited them. Without a path,
        # every ingest is treated as fresh (manifest=None). The pipeline commits
        # via store.encode + store.put_with_metadata, so the store is the committer.
        manifest = self._manifest
        if manifest is None and self._store_path is not None:
            from .ingest import IngestManifest
            manifest = IngestManifest.load_or_init(self._store_path, self.store.model_id())

        pipe = IngestPipeline(self.store, manifest=manifest)
        extra = {"kind": "source", "doc_title": title, "uri": uri or ""}
        if is_text:
            rep = pipe.ingest_text(
                content, document_id=document_id or title, extra_metadata=extra)
        else:
            rep = pipe.ingest_file(
                content, document_id=document_id, extra_metadata=extra)

        # Chunks the re-ingest replaced are superseded in the store, so beliefs
        # citing them surface as stale — the maintenance loop self-drives.
        for old in (getattr(rep, "superseded_frame_ids", None) or []):
            try:
                self.store.supersede(old)
            except Exception:
                pass
        if manifest is not None and self._store_path is not None:
            try:
                manifest.save(self._store_path)
            except Exception:
                pass

        return SourceDoc(
            doc_id=rep.document_id, doc_title=title,
            n_chunks=rep.chunks_committed or len(rep.frame_ids),
            status=rep.status, chunk_ids=list(rep.frame_ids),
        )

    def cite(self, belief_id: str, chunk_id: str, strength: float = 1.0) -> None:
        """Attach evidence: belief `cites` a source chunk (strength 0–1)."""
        self._ensure_relations()
        self.store.assert_relation(belief_id, chunk_id, REL_CITES, float(strength))

    def evidence_for(self, query: str, k: int = 8, tau: float = 0.50) -> list[Source]:
        """Suggested citations — source chunks geometrically near a claim.
        The 'find the passages that support this' affordance, from shared
        geometry (no edge required)."""
        out: list[Source] = []
        for fid, score in self._search_frames(query, k, tau):
            s = self._source(fid, score=score)
            if s is None:
                continue
            out.append(s)
            if len(out) >= k:
                break
        return out

    def source_backing(self, chunk_id: str) -> list[Belief]:
        """Which beliefs cite this passage — 'this evidence backs N claims'."""
        out: list[Belief] = []
        for hit in self.store.structural_neighbors(chunk_id, [REL_CITES], "incoming"):
            b = self._belief(hit.frame_id)
            if b is not None:
                out.append(b)
        return out

    def documents(self) -> list[SourceDoc]:
        """Ingested documents, grouped from source chunks."""
        docs: dict = {}
        for fid in self.store.frame_ids():
            s = self._source(fid)
            if s is None:
                continue
            d = docs.get(s.doc_id)
            if d is None:
                d = SourceDoc(doc_id=s.doc_id, doc_title=s.doc_title, n_chunks=0, chunk_ids=[])
                docs[s.doc_id] = d
            d.n_chunks += 1
            d.chunk_ids.append(s.id)
        return list(docs.values())

    def stale_citations(self) -> list[dict]:
        """Beliefs that cite a source chunk which has since been SUPERSEDED
        (e.g. by a re-ingest of a revised document) — the maintenance signal
        that a conclusion rests on outdated evidence."""
        from seraph import FrameStatus
        out: list[dict] = []
        for fid in self.store.frame_ids():
            f = self.store.get_frame(fid)
            if f is None or f.status != FrameStatus.Superseded:
                continue
            try:
                meta = json.loads(f.metadata_json or "{}")
            except json.JSONDecodeError:
                meta = {}
            if meta.get("kind") != "source":
                continue
            for b in self.source_backing(fid):
                if self._is_superseded(b.id):
                    continue  # a retired belief is resolved — off the live signal
                out.append({"belief": b, "chunk_id": fid,
                            "doc_title": meta.get("doc_title", "")})
        return out

    # -- deliverable ----------------------------------------------------- #
    def report(self, belief_id: str, title: Optional[str] = None) -> str:
        """Render a conclusion and its full provenance as a cited Markdown memo.

        Walks `why()` — the derivation tree — collects every cited passage into
        a numbered reference list, folds in any open disagreements touching the
        reasoning, and stamps the chain-verification status. The output is the
        tamper-evident belief graph as a document a person can read and defend.
        """
        prov = self.why(belief_id)
        if prov is None:
            return ""

        refs: list = []
        ref_index: dict = {}

        def cite_marks(cites) -> str:
            nums = []
            for s in cites:
                if s.id not in ref_index:
                    refs.append(s); ref_index[s.id] = len(refs)
                nums.append(ref_index[s.id])
            return "".join(f" [{n}]" for n in sorted(nums))

        tree_ids: set = set()
        reasoning: list = []

        def walk(p, depth, is_root):
            if p.belief.id in tree_ids:
                return
            tree_ids.add(p.belief.id)
            if not is_root:
                indent = "    " * (depth - 1)
                reasoning.append(
                    f"{indent}- **{p.belief.agent}** — {p.belief.claim}{cite_marks(p.cites)}")
            for ch in p.derived_from:
                walk(ch, depth + 1, False)

        walk(prov, 0, True)
        root_marks = cite_marks(prov.cites)

        dis = [d for d in self.disagreements()
               if d.from_id in tree_ids or d.to_id in tree_ids]
        contributors = sorted({b.agent for b in
                               (self._belief(i) for i in tree_ids) if b})
        ok, _ = self.verify()

        L: list = []
        L.append(f"# {title or 'Research Memo'}")
        L.append("")
        L.append(f"**Conclusion.** {prov.belief.claim}{root_marks}")
        L.append("")
        L.append(f"*Attributed to **{prov.belief.agent}** · confidence "
                 f"{prov.belief.confidence:.2f} · commons chain "
                 f"{'verified' if ok else 'VERIFICATION FAILED'}.*")
        L.append("")
        if reasoning:
            L.append("## Reasoning")
            L.append("")
            L.append("This conclusion is derived from the following attributed beliefs:")
            L.append("")
            L.extend(reasoning)
            L.append("")
        if dis:
            L.append("## Open disagreements")
            L.append("")
            L.append("The reasoning above touches unresolved conflicts in the commons:")
            L.append("")
            for d in dis:
                L.append(f"- **{d.by_agent}** refutes **{d.to_agent}** — "
                         f"“{d.from_claim}” contests “{d.to_claim}”")
            L.append("")
        if refs:
            L.append("## Evidence")
            L.append("")
            for i, s in enumerate(refs, 1):
                sec = s.heading_path[-1] if s.heading_path else ""
                loc = f" — {sec}" if sec else ""
                L.append(f"{i}. **{s.doc_title}**{loc}. “{s.passage[:320].strip()}…”")
            L.append("")
        L.append("---")
        L.append("")
        L.append(
            f"*Generated from an Agora research commons — {len(tree_ids)} "
            f"attributed belief(s) from {len(contributors)} contributor(s), "
            f"{len(refs)} cited source passage(s). Every claim is a committed, "
            f"attributed frame; the record is tamper-evident and its provenance "
            f"chain re-verified ({'valid' if ok else 'INVALID'}) at generation time.*")
        return "\n".join(L)


class Agora(AgoraOps):
    """A shared belief commons that OWNS its SeraphStore (opens/creates it).

    Convenience for standalone use (CLI, tests, scripts). Servers that
    already hold an open store should use `AgoraOps(store)` directly.
    """

    def __init__(
        self,
        path: str,
        model_id: str = "BAAI/bge-small-en-v1.5",
        reset: bool = False,
    ) -> None:
        self.path = path
        if reset:
            for ext in ("", ".gidx", ".manifest.json", ".lock"):
                p = path + ext
                if os.path.exists(p):
                    os.remove(p)
        if os.path.exists(path):
            store = SeraphStore.open(path)
        else:
            cfg = StoreConfig(model_id=model_id)
            cfg.format_version = 3
            # Small commons: let regions form quickly, no age gate.
            cfg.eigen_threshold = 3
            cfg.eigen_min_age_s = 0.0
            store = SeraphStore.create(path, cfg, [], None)
        super().__init__(store, store_path=path)  # enables manifest-tracked ingest

    def close(self) -> None:
        self.store.close()


class Agent:
    """An agent's bound handle into the commons. Carries only an id."""

    def __init__(self, agora: Agora, agent_id: str) -> None:
        self.agora = agora
        self.id = agent_id

    def assert_belief(self, claim: str, **kw) -> tuple[str, list[Collision]]:
        return self.agora.assert_belief(self.id, claim, **kw)

    def consult(self, context: str, **kw) -> list[Belief]:
        kw.setdefault("exclude_agent", None)
        return self.agora.consult(context, **kw)

    def refute(self, target_id: str, claim: str, **kw) -> tuple[str, list[Collision]]:
        """Assert a counter-belief that refutes `target_id`."""
        return self.agora.assert_belief(self.id, claim, refutes=[target_id], **kw)

    def why(self, belief_id: str) -> Optional[Provenance]:
        return self.agora.why(belief_id)

    def challenges(self, belief_id: str):
        return self.agora.challenges(belief_id)
