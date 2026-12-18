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

Attribution is by metadata (the `agent` field): queryable, and not signed
per agent.
"""
from __future__ import annotations

import json
import os
import os.path as _op
from dataclasses import dataclass, field
from datetime import datetime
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
from seraph import FrameStatus, SeraphStore, StoreConfig  # noqa: E402


REL_DERIVED_FROM = "derived_from"
REL_SUPPORTS = "supports"
REL_REFUTES = "refutes"
REL_CITES = "cites"  # belief -> source chunk (evidence)
_RELATIONS = (REL_DERIVED_FROM, REL_SUPPORTS, REL_REFUTES, REL_CITES)

# -- similarity thresholds ------------------------------------------------- #
# Shared by Agora and everything built on it (Ergon, Zetesis).
#
# Every search asks the store for its full ranking (tau 0.0) and the threshold
# is applied to the returned scores, in one place (`live_search`). A threshold
# is then a statement about relevance only, and the same code applies it
# whether the hit came from a search or from a direct cosine.
RETRIEVE_TAU = 0.0

# A similarity threshold cannot be a fixed number, because similarity is
# relative to what a store holds. A store's background — how alike its
# unrelated frames are — depends on its content: a single-project commons sits
# higher than a mixed one, and the level moves as material arrives. A fixed
# 0.62 stands out on one store and is background noise on another.
#
# So every threshold (collision, consult, evidence, restatement, novelty,
# corroboration) is written as its value on a store whose background is
# REFERENCE_TAU and is rescaled to the store it is applied to by `store_tau`.
# 0.5 is what `resolve_tau` returns for a store that has no background of its
# own yet, so on a new store each threshold is exactly its written value and it
# starts to move as the store fills.
REFERENCE_TAU = 0.5

# Writes between calls to `fixup_warp()`, which refreshes the store's persisted
# calibration when it has drifted. The single writer makes the call.
RECALIBRATE_EVERY = 32


def store_tau(store, tau: float) -> float:
    """Rescale a threshold written at REFERENCE_TAU to `store`'s background.

    The threshold keeps its place in the headroom between the background and
    1.0: `loose + (tau - ref) / (1 - ref) * (1 - loose)`, where `loose` is the
    store's own background similarity, `resolve_tau("loose")`. At loose = 0.5
    it is the identity; 0.62 becomes 0.70 at loose 0.60 and 0.89 at loose 0.85.
    A threshold below the reference (consult 0.45) lands the same fraction
    below the store's background.
    """
    try:
        loose = float(store.resolve_tau("loose"))
    except Exception:
        return tau
    if not 0.0 < loose < 1.0:
        return tau
    return loose + (tau - REFERENCE_TAU) / (1.0 - REFERENCE_TAU) * (1.0 - loose)


def to_time(when) -> Optional[int]:
    """A point in time as the store takes it: microseconds since the epoch.

    Accepts None, an aware `datetime`, an ISO-8601 string with an offset
    ("2026-11-05T14:00:00Z"), or epoch microseconds. A naive datetime has no
    defined instant and is refused.
    """
    if when is None:
        return None
    if isinstance(when, bool):
        raise ValueError("a time must be a datetime, an ISO-8601 string or epoch microseconds")
    if isinstance(when, (int, float)):
        return int(when)
    if isinstance(when, str):
        text = when.strip()
        if text.lstrip("-").isdigit():
            return int(text)
        when = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)
    if isinstance(when, datetime):
        if when.tzinfo is None:
            raise ValueError("a time must carry a timezone (a naive datetime has no defined instant)")
        return int(when.timestamp() * 1_000_000)
    raise ValueError("a time must be a datetime, an ISO-8601 string or epoch microseconds")


def live_at(store, frame_id: str, when: int) -> bool:
    """Was this frame live at `when`? It was unless it had been retired by then
    (`lifecycle` records when a frame was superseded)."""
    retired = store.lifecycle(frame_id).retired
    return retired is None or retired.committed_at > when


def live_search(store, query, k: int, tau: float, *, as_of=None, since=None,
                occurred=None) -> list:
    """The store's `k` best live hits for `query` that score at least `tau`.

    `query` is an embedding or text. The store is searched at `RETRIEVE_TAU`
    and `tau` is applied to the returned scores. Superseded frames are not
    returned; frames filed under them are.

    Time, each bound a `to_time` value:

    - `since` — only frames written at or after it.
    - `as_of` — the store as it stood then: only frames written by that time,
      and live AT that time, so a frame retired later is returned.
    - `occurred` — `(after, before)` on when the content happened (the
      `occurred_at` given when it was written; a frame without one is placed
      by when it was written).
    """
    as_of, since = to_time(as_of), to_time(since)
    kw = {}
    if as_of is not None or since is not None:
        kw["committed"] = (since, as_of)
    if occurred is not None:
        kw["occurred"] = (to_time(occurred[0]), to_time(occurred[1]))
    return [h for h in store.search(query, k, RETRIEVE_TAU, **kw) if h.score >= tau]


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
    superseded: bool = False      # retired/resolved; only surfaced on the audit path
    occurred_at: Optional[int] = None  # when the content happened, if the author said (µs)


@dataclass
class Route:
    """One way the record leads from one item to another."""
    reached: bool
    steps: list                      # the Beliefs / Sources along it, in order
    bridge: Optional[object] = None  # the item this way goes THROUGH; None for the direct way
    stretch: float = 0.0             # how far the route wanders: 1.0 is direct, higher is looser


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
    superseded: bool = False  # a re-ingest replaced this passage — cite is stale
    timestamp: int = 0        # when it was written (µs)
    occurred_at: Optional[int] = None  # when its content happened, if stated (µs)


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

        `store.declare_relation` writes to the store on every call, so we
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
    def _belief(self, fid: str, score: float = 0.0,
                include_superseded: bool = False) -> Optional[Belief]:
        f = self.store.get_frame(fid)
        if f is None:
            return None
        # Retired/resolved beliefs are off the live surface. `search` already
        # excludes them in the engine; the full-scan path has to check too, or
        # `retire`/`resolve` would be invisible to gardener/transcript and a
        # superseded belief would resurface as a "duplicate" of its successor.
        if not include_superseded and f.status == FrameStatus.Superseded:
            return None
        try:
            meta = json.loads(f.metadata_json or "{}")
        except json.JSONDecodeError:
            meta = {}
        # No `kind` → a structural frame (genesis, system, relation declaration), not a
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
            superseded=(f.status == FrameStatus.Superseded),
            occurred_at=getattr(f, "occurred_at", None),
        )

    def belief_ids(self, include_superseded: bool = False) -> list[str]:
        out = []
        for fid in self.store.frame_ids():
            if self._belief(fid, include_superseded=include_superseded) is not None:
                out.append(fid)
        return out

    def _source(self, fid: str, score: float = 0.0,
                include_superseded: bool = False) -> Optional[Source]:
        f = self.store.get_frame(fid)
        if f is None:
            return None
        # Superseded chunks (a re-ingested document's old text) stay citable for
        # audit but are not live evidence. `stale_citations` finds them by
        # scanning status directly, so it is unaffected by this filter.
        if not include_superseded and f.status == FrameStatus.Superseded:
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
            superseded=(f.status == FrameStatus.Superseded),
            timestamp=int(f.timestamp), occurred_at=getattr(f, "occurred_at", None),
        )

    def _search_frames(self, query: str, k: int, tau: float, *, as_of=None, since=None,
                       occurred=None) -> list[tuple[str, float]]:
        """Retrieve the topical neighbourhood, over-fetched. Callers filter by
        `kind` — the commons holds beliefs AND (more numerous) source chunks in
        one geometry, so over-fetch before selecting one
        population."""
        emb = self.store.encode(query)
        fetch = min(200, max(k * 5, k + 40))
        floor = store_tau(self.store, tau)   # `tau` is written at REFERENCE_TAU
        return [(h.frame_id, h.score)
                for h in live_search(self.store, emb, fetch, floor, as_of=as_of,
                                     since=since, occurred=occurred)]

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
        occurred_at=None,
    ) -> tuple[str, list[Collision]]:
        self._ensure_relations()  # write path — declare graph relations if missing
        emb = self.store.encode(claim)
        m = {"kind": kind, "agent": agent, "confidence": confidence}
        if meta:
            m.update(meta)
        # `occurred_at` is when the claim's content happened, if that is not now.
        # The store records when it was written regardless; the two are separate.
        bid = self.store.put(claim.encode("utf-8"), emb, metadata=json.dumps(m),
                             occurred_at=to_time(occurred_at))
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
        # `tau` is written at REFERENCE_TAU; +1 because the belief finds itself
        hits = live_search(self.store, emb, k + 1, store_tau(self.store, tau))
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
        self, context: str, k: int = 8, tau: float = 0.50, exclude_agent: Optional[str] = None,
        *, as_of=None, since=None, occurred=None,
    ) -> list[Belief]:
        """What does the commons already know near this subproblem? Beliefs
        only — source chunks in the same geometry are filtered out."""
        out: list[Belief] = []
        # Time (each a datetime, ISO-8601 string or epoch microseconds; see `to_time`):
        #   as_of    the commons as it stood then — what was live at that moment,
        #            including beliefs that have been retired since
        #   since    only what was written at or after then
        #   occurred (after, before) on when the content HAPPENED, as its author
        #            stated; a belief with no stated time is placed by when it
        #            was written
        for fid, score in self._search_frames(context, k, tau, as_of=as_of, since=since,
                                              occurred=occurred):
            b = self._belief(fid, score=score, include_superseded=as_of is not None)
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

    # -- the record, read as a record ------------------------------------ #
    def _item(self, fid: str):
        """A belief or a source by id, retired or not; None for a structural frame."""
        return (self._belief(fid, include_superseded=True)
                or self._source(fid, include_superseded=True))

    def _endpoint(self, x: str) -> Optional[str]:
        """An endpoint given as an id, or as text standing for the item that fits it best."""
        try:
            if self.store.get_frame(x) is not None:
                return x
        except Exception:
            pass
        # a description may point at something since retired: it is still on the record
        hits = self.store.search(self.store.encode(x), 1, RETRIEVE_TAU, include_superseded=True)
        return hits[0].frame_id if hits else None

    def backstory(self, context: str, k: int = 20, tau: float = 0.45, *, as_of=None,
                  since=None) -> list:
        """What the record holds about a subject, OLDEST FIRST — the arc that led
        to where things stand, where `consult` gives what is most relevant now.
        Beliefs and sources both, retired ones included (each says so). Read it
        to catch up on a subject before working on it. `tau` is the relevance
        bar, written and rescaled like every other threshold.

        It is the same search `consult` runs, asked for retired frames as well
        and for the result in the order things happened (`order="oldest"`:
        by when the content happened where that was stated, else when it was
        written)."""
        as_of, since = to_time(as_of), to_time(since)
        kw = {"committed": (since, as_of)} if (as_of is not None or since is not None) else {}
        floor = store_tau(self.store, tau)
        hits = self.store.search(self.store.encode(context), max(k * 3, k + 20), RETRIEVE_TAU,
                                 include_superseded=True, order="oldest", **kw)
        out = []
        for h in hits:
            if h.score < floor:
                continue
            item = self._item(h.frame_id)
            if item is not None:
                out.append(item)
        return out[:k]

    def routes(self, a: str, b: str, max_routes: int = 5, *, as_of=None) -> list[Route]:
        """How `a` led to `b`: the distinct ways the record runs FORWARD from one
        to the other, each with the item it goes through. Each end is an id, or
        text standing for the item that fits it best. An empty list means the
        record holds no line from `a` to `b` — which is itself an answer.

        These are routes over what each item attached to when it was written, so
        they show how the work actually unfolded, not what anyone declared;
        `why` reads the declared derivation."""
        ia, ib = self._endpoint(a), self._endpoint(b)
        if ia is None or ib is None or ia == ib:
            return []
        out = []
        for c in self.store.connections(ia, ib, max_routes, True, True, as_of=to_time(as_of)):
            chain = c.chain
            if not chain.reached:
                continue
            steps = [it for it in (self._item(f) for f in chain.frame_ids) if it is not None]
            out.append(Route(reached=True, steps=steps,
                             bridge=self._item(c.bridge) if c.bridge else None,
                             stretch=float(chain.coherence.stretch)))
        return out

    def why(self, belief_id: str, _depth: int = 0, _seen: Optional[set] = None) -> Optional[Provenance]:
        """Walk the derivation graph across all agents."""
        if _seen is None:
            _seen = set()
        if belief_id in _seen or _depth > 40:  # cycle guard; _seen does the real work
            return None
        _seen.add(belief_id)
        # Provenance is the audit surface: a conclusion that was derived from a
        # belief its author later superseded (a revised spec, a withdrawn
        # claim) still rests on it historically. Dropping the node would cut
        # the tree and lose the passages beneath it; `Belief.superseded` lets
        # report() mark it instead. (Same rule as superseded passages below.)
        b = self._belief(belief_id, include_superseded=True)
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
            # Provenance is the audit surface: show what the belief actually
            # rests on, including passages a re-ingest has since superseded.
            # Dropping them would render a cited conclusion as unevidenced.
            # `Source.superseded` lets the caller mark it; `stale_citations`
            # is the signal that it needs re-citing.
            s = self._source(hit.frame_id, include_superseded=True)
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
        # the bands are written at REFERENCE_TAU, like every threshold here
        converging = store_tau(self.store, 0.70)
        contested = store_tau(self.store, 0.55)
        reading = ("converging" if coh >= converging
                   else "contested" if coh >= contested else "fragmenting")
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
        occurred_at=None,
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
        # via store.encode + store.put(metadata=...), so the store is the committer.
        manifest = self._manifest
        if manifest is None and self._store_path is not None:
            from .ingest import IngestManifest
            manifest = IngestManifest.load_or_init(self._store_path, self.store.model_id())

        pipe = IngestPipeline(self.store, manifest=manifest)
        extra = {"kind": "source", "doc_title": title, "uri": uri or ""}
        if is_text:
            rep = pipe.ingest_text(
                content, document_id=document_id or title, extra_metadata=extra,
                occurred_at=to_time(occurred_at))
        else:
            rep = pipe.ingest_file(
                content, document_id=document_id, extra_metadata=extra,
                occurred_at=to_time(occurred_at))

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

    def evidence_for(self, query: str, k: int = 8, tau: float = 0.50, *, as_of=None,
                     since=None, occurred=None) -> list[Source]:
        """Suggested citations — source chunks geometrically near a claim.
        The 'find the passages that support this' affordance, from shared
        geometry (no edge required)."""
        out: list[Source] = []
        for fid, score in self._search_frames(query, k, tau, as_of=as_of, since=since,
                                              occurred=occurred):
            s = self._source(fid, score=score, include_superseded=as_of is not None)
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
                # A superseded step is still part of the derivation's history,
                # but a reader must not mistake it for a live claim.
                old = " ⚠ *superseded*" if p.belief.superseded else ""
                reasoning.append(
                    f"{indent}- **{p.belief.agent}** — {p.belief.claim}{cite_marks(p.cites)}{old}")
            for ch in p.derived_from:
                walk(ch, depth + 1, False)

        walk(prov, 0, True)
        root_marks = cite_marks(prov.cites)
        if prov.belief.superseded:
            root_marks += " ⚠ *this belief has been superseded*"

        dis = [d for d in self.disagreements()
               if d.from_id in tree_ids or d.to_id in tree_ids]
        contributors = sorted({b.agent for b in
                               (self._belief(i, include_superseded=True)
                                for i in tree_ids) if b})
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
                # A superseded passage still backs the claim historically, but a
                # reader must not mistake it for current evidence.
                stale = " ⚠ *superseded — re-cite*" if s.superseded else ""
                L.append(f"{i}. **{s.doc_title}**{loc}. “{s.passage[:320].strip()}…”{stale}")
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
            for ext in ("", ".manifest.json", ".lock"):
                p = path + ext
                if os.path.exists(p):
                    os.remove(p)
        if os.path.exists(path):
            store = SeraphStore.open(path)
        else:
            cfg = StoreConfig(model_id=model_id)
            # Small commons: let regions form quickly, no age gate.
            cfg.eigen_threshold = 3
            cfg.eigen_min_age_s = 0.0
            store = SeraphStore.create(path, cfg, [], None)
        super().__init__(store, store_path=path)  # enables manifest-tracked ingest
        self._writes = 0

    def wrote(self) -> None:
        """Tell the commons a write just landed. The owning process calls this
        after each mutating operation; on the first and every
        `RECALIBRATE_EVERY`th it calls `fixup_warp()`, which refreshes the
        store's persisted calibration if it has drifted — the background every
        threshold is scaled against (`store_tau`). Never called on open, so a
        commons that is only read is never written to."""
        if self._writes % RECALIBRATE_EVERY == 0:
            try:
                self.store.fixup_warp()
            except Exception:
                pass   # calibration must never fail a write
        self._writes += 1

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
