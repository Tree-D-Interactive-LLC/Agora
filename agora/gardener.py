"""The Gardener — keeps a research commons honest as it grows.

Accumulation is not improvement: a growing store of past beliefs makes retrieval
worse — stale facts, silent contradictions, unsupported claims — unless something
*tends* it. SERAPH surfaces the signals (contradiction, drift, supersession);
the Gardener unifies them into one periodic worklist and gives you one-call
helpers to act.

Design stance: **advisory, not autonomous.** The Gardener never silently mutates
an attributed epistemic record — consolidating two agents' identical beliefs
would erase the fact that they agreed *independently*; retiring stale evidence is
a judgment call. It reports what needs attention and provides explicit
`retire` / `resolve` helpers for when a human or agent decides. That division —
substrate surfaces, judgment resolves — is the whole point.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from .core import AgoraOps, Belief, store_tau


@dataclass
class DupCluster:
    claim: str
    belief_ids: list
    agents: list


@dataclass
class OpenConflict:
    by_agent: str
    from_id: str
    from_claim: str
    to_agent: str
    to_id: str
    to_claim: str
    age_days: float


@dataclass
class GardenReport:
    n_beliefs: int
    n_agents: int
    n_sources: int
    chain_valid: bool
    exact_duplicates: list = field(default_factory=list)      # DupCluster
    possible_restatements: list = field(default_factory=list)  # (a_id,b_id,cos,claims)
    open_conflicts: list = field(default_factory=list)         # OpenConflict
    stale_cited: list = field(default_factory=list)            # {belief, chunk_id, doc_title}
    unsupported: list = field(default_factory=list)            # Belief (no basis)
    load_bearing: list = field(default_factory=list)           # {belief, dependents}
    drift: list = field(default_factory=list)                  # {frame_id, drift_score, ...}

    @property
    def needs_attention(self) -> int:
        return (len(self.exact_duplicates) + len(self.possible_restatements)
                + len(self.open_conflicts) + len(self.stale_cited)
                + len(self.unsupported) + len(self.drift))


def _cos(a, b) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class Gardener:
    def __init__(self, ops: AgoraOps) -> None:
        self.ops = ops  # AgoraOps or Agora

    # -- inspect --------------------------------------------------------- #
    def survey(self, restate_tau: float = 0.93) -> GardenReport:
        ops = self.ops
        ids = ops.belief_ids()
        beliefs = [ops._belief(i) for i in ids]
        beliefs = [b for b in beliefs if b is not None]
        embs = {b.id: ops.store.get_frame(b.id).embedding for b in beliefs}

        # exact duplicates — identical claim text (independent agreement OR redundancy)
        by_claim: dict = {}
        for b in beliefs:
            by_claim.setdefault(b.claim.strip().lower(), []).append(b)
        exact = [DupCluster(claim=g[0].claim,
                            belief_ids=[b.id for b in g],
                            agents=[b.agent for b in g])
                 for g in by_claim.values() if len(g) >= 2]

        # refutes pairs (to exclude from restatement candidates)
        refutes_pairs = set()
        for d in ops.disagreements():
            refutes_pairs.add(frozenset((d.from_id, d.to_id)))

        # possible restatements — geometrically near, not identical, not opposed.
        # `restate_tau` is written at the reference background and applied at
        # this store's own (core.store_tau).
        restate_tau = store_tau(ops.store, restate_tau)
        restate = []
        for i in range(len(beliefs)):
            for j in range(i + 1, len(beliefs)):
                a, b = beliefs[i], beliefs[j]
                if a.claim.strip().lower() == b.claim.strip().lower():
                    continue
                if frozenset((a.id, b.id)) in refutes_pairs:
                    continue
                c = _cos(embs[a.id], embs[b.id])
                if c >= restate_tau:
                    restate.append((a.id, b.id, round(c, 3), a.claim, b.claim))
        restate.sort(key=lambda t: -t[2])

        # open conflicts, aged
        now_us = time.time() * 1e6
        conflicts = []
        for d in ops.disagreements():
            f = ops.store.get_frame(d.from_id)
            age = (now_us - f.timestamp) / (86400 * 1e6) if f else 0.0
            conflicts.append(OpenConflict(
                by_agent=d.by_agent, from_id=d.from_id, from_claim=d.from_claim,
                to_agent=d.to_agent, to_id=d.to_id, to_claim=d.to_claim,
                age_days=round(age, 1)))

        # stale-cited beliefs
        stale = ops.stale_citations()

        # unsupported — a claim with no derivation, no evidence, no support
        unsupported = []
        for b in beliefs:
            has = (ops.store.structural_neighbors(b.id, ["derived_from"], "outgoing")
                   or ops.store.structural_neighbors(b.id, ["cites"], "outgoing")
                   or ops.store.structural_neighbors(b.id, ["supports"], "outgoing"))
            if not has:
                unsupported.append(b)

        # load-bearing — most depended-upon beliefs
        load = []
        for b in beliefs:
            deps = ops.store.structural_neighbors(b.id, ["derived_from"], "incoming")
            if len(deps) >= 2:
                load.append({"belief": b, "dependents": len(deps)})
        load.sort(key=lambda x: -x["dependents"])

        # drift — best-effort (needs eigenframe regions; sparse on small stores)
        drift = []
        try:
            for a in ops.store.drift_report(10, 0.25):
                drift.append({"frame_id": a.frame_id, "drift_score": round(a.drift_score, 3),
                              "snippet": a.frame_snippet[:80]})
        except Exception:
            pass

        ok, _ = ops.verify()
        return GardenReport(
            n_beliefs=len(beliefs),
            n_agents=len({b.agent for b in beliefs}),
            n_sources=sum(d.n_chunks for d in ops.documents()),
            chain_valid=ok,
            exact_duplicates=exact, possible_restatements=restate,
            open_conflicts=conflicts, stale_cited=stale,
            unsupported=unsupported, load_bearing=load, drift=drift,
        )

    # -- render ---------------------------------------------------------- #
    def render(self, r: Optional[GardenReport] = None) -> str:
        r = r or self.survey()
        L = ["# State of the Commons", ""]
        L.append(f"{r.n_beliefs} beliefs · {r.n_agents} contributors · {r.n_sources} "
                 f"source passages · chain {'verified' if r.chain_valid else 'FAILED'}")
        L.append(f"**{r.needs_attention} item(s) need attention.**")
        L.append("")

        if r.open_conflicts:
            L.append(f"## Open contradictions ({len(r.open_conflicts)}) — resolve")
            for c in r.open_conflicts:
                L.append(f"- **{c.by_agent}** refutes **{c.to_agent}** ({c.age_days}d open): "
                         f"“{c.from_claim[:70]}” ⟂ “{c.to_claim[:70]}”")
            L.append("")
        if r.stale_cited:
            L.append(f"## Stale evidence ({len(r.stale_cited)}) — re-cite or retire")
            for s in r.stale_cited:
                L.append(f"- [{s['belief'].agent}] “{s['belief'].claim[:70]}” "
                         f"rests on a superseded passage in *{s['doc_title']}*")
            L.append("")
        if r.exact_duplicates:
            L.append(f"## Exact duplicates ({len(r.exact_duplicates)})")
            for d in r.exact_duplicates:
                same = len(set(d.agents)) == 1
                tag = "self-restatement — safe to retire extras" if same \
                      else "independent agreement — keep as consensus signal"
                L.append(f"- {d.agents} — “{d.claim[:64]}” ({tag})")
            L.append("")
        if r.possible_restatements:
            L.append(f"## Possible restatements ({len(r.possible_restatements)}) — review")
            for a_id, b_id, c, ac, bc in r.possible_restatements[:8]:
                L.append(f"- cos {c}: “{ac[:52]}” ≈ “{bc[:52]}”")
            L.append("")
        if r.unsupported:
            L.append(f"## Unsupported ({len(r.unsupported)}) — cite evidence or firm up")
            for b in r.unsupported:
                L.append(f"- [{b.agent}] “{b.claim[:76]}” (no derivation, no evidence)")
            L.append("")
        if r.load_bearing:
            L.append(f"## Load-bearing ({len(r.load_bearing)}) — high blast radius if wrong")
            for x in r.load_bearing:
                L.append(f"- {x['dependents']} conclusion(s) rest on "
                         f"[{x['belief'].agent}] “{x['belief'].claim[:60]}”")
            L.append("")
        if r.drift:
            L.append(f"## Drifting regions ({len(r.drift)})")
            for d in r.drift:
                L.append(f"- drift {d['drift_score']}: {d['snippet']}")
            L.append("")
        if r.needs_attention == 0:
            L.append("*Nothing needs attention — the commons is coherent.*")
        return "\n".join(L)

    # -- act (explicit; never automatic) --------------------------------- #
    def retire(self, belief_id: str, reason: str = "") -> dict:
        """Soft-forget a belief (supersede): removed from consult/search, retained
        in the record for audit. For stale, disproven, or redundant beliefs."""
        rid = self.ops.store.supersede(belief_id)
        return {"retired": rid, "reason": reason}

    def resolve(self, keep_id: str, retire_id: str, reason: str = "") -> dict:
        """Resolve a contradiction: keep one side, retire (supersede) the other.
        Both remain in the auditable record; only the retired one leaves the live
        surface."""
        rid = self.ops.store.supersede(retire_id)
        return {"kept": keep_id, "retired": rid, "reason": reason}
