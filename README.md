# Agora

**A research reinforcement memory for AI systems — attributed, contradiction-aware,
evidence-cited, and tamper-evident. Built on SERAPH.**

> `seraph-memory` is *"an AI that remembers."*
> **Agora is *"an AI whose memory can't lie to itself or to you."***

---

## What Agora is

Agora is a shared memory that one or more AIs — or a single AI across many
sessions — write findings into. Unlike a plain notebook or a vector database,
every note carries four guarantees:

1. **Authorship** — every belief is stamped with the agent that asserted it.
2. **Conflict-flagging** — beliefs that land in the same semantic region are
   surfaced *at write time*; a `refutes` edge records a judged disagreement.
3. **Source-tracing** — any conclusion walks back, across every contributor,
   through the beliefs and the **document passages** it rests on.
4. **Tamper-proof** — the whole record is one SERAPH `.sfg` file whose
   cryptographic chain re-verifies; nothing was altered after the fact.

A *belief* is the unit: a claim, attributed to an agent, positioned by its
meaning in a self-organizing geometry, linked to what it derives from, cites,
supports, or refutes. A *source* is a document brought in as citable passages.
The store organizes itself, flags its own contradictions, traces every claim to
a passage, tends itself, and proves it wasn't altered.

## Why it's useful

A vector DB (mem0, Zep, plain RAG) stores notes and fetches similar ones — but
it doesn't know **who** wrote a note, doesn't notice when two notes **conflict**,
doesn't track what a note is **based on**, and old wrong notes pollute retrieval
forever. Agora adds exactly those missing things, and the payoff compounds:

- **Coordination without messaging.** An agent's finding lands in the same
  topic region as related work; `consult` surfaces it by *meaning*, not by
  address. Two agents (or two sessions) working the same subproblem meet in the
  geometry without a message bus — and avoid redoing each other's work.
- **Disagreements surface, attributed.** When a new belief contradicts an
  existing one, it's flagged the moment it's written, with both authors named —
  not three hops downstream when it causes a failure.
- **Every conclusion is defensible.** `why()` traces a result back through each
  contributor to the primary passages; `report()` renders it as a cited memo you
  can hand an editor, an auditor, or a court.
- **It stays honest as it grows.** The `gardener` surfaces stale evidence,
  duplicates, unsupported claims, and open contradictions so accumulation
  *compounds* instead of *rots*.

Concrete framing — you're researching a company over three weeks:

- Week 1 the AI notes *"the CFO left in 2022."* Week 2 a source says 2023. A
  vector DB stores both silently; **Agora flags the contradiction, with each
  source.**
- Week 3 the AI concludes *"buy."* You ask *why?* — **Agora traces it to three
  earlier notes, one from a source you later found unreliable.**
- Months on: *"what did we actually know, and when?"* — **the file answers, and
  proves it wasn't edited.**

## When to reach for it — and when not

**Reach for it** when memory is **contested**: multiple sources or authors who
can disagree, where being wrong has consequences and it matters who concluded
what, when, and on what basis — research, journalism, investment diligence,
legal case-building, scientific literature, compliance.

**Don't** reach for it for plain solo recall. If you just need "an AI that
remembers," use `seraph-memory` (remember/recall). Agora's authorship / conflict
/ derivation machinery only earns its cost on contested knowledge. It is also
*not* a general chat-with-your-PDFs tool — that's commodity RAG; Agora is for
knowledge that must stay *honest under disagreement over time*.

---

## Install

The only dependency is the SERAPH engine wheel (`seraph-db-onnx`, the ONNX-CUDA
encoder). The ingest pipeline for sources is **vendored in** (`agora/ingest/`), so
there's nothing else to install. From a clone of this repo:

```bash
pip install seraph_db_onnx-0.5.2-cp38-abi3-<platform>.whl   # from the SERAPH GitHub Release
pip install -e .          # installs agora (core + gardener + agora.mcp)
```

Agora needs SERAPH 0.5.2 or later; the engine wheel is installed from the SERAPH
GitHub Release. The second command registers the `agora-mcp` console script. The engine wheel uses an ONNX-CUDA encoder, so a CUDA-capable GPU with
`onnxruntime-gpu` is expected.

## Quickstart (Python)

```python
from agora import Agora

commons = Agora("research.sfg")                       # create or open a commons
me = commons.join("analyst")                          # bind an agent id

# bring in a source document as citable passages
doc = commons.ingest_source(open("filing.md").read(), title="10-K 2024")

# find the passage that supports a claim, then assert a cited belief
ev = commons.evidence_for("revenue growth and margin trend")
bid, collisions = me.assert_belief(
    "Revenue grew 18% while gross margin compressed 3 points.",
    cites=[ev[0].id])
for c in collisions:                                  # anyone already near this?
    print(f"collides with {c.other_agent}: {c.other_claim}")

# build on it; disagree with something by refuting it
me.assert_belief("The margin compression signals pricing pressure.",
                 derived_from=[bid])

# read the commons
commons.consult("what's the margin story")            # beliefs near a question
commons.why(bid)                                      # provenance → passages
commons.disagreements()                               # the contradiction inbox
print(commons.report(bid, title="Margin analysis"))  # cited memo (Markdown)

# keep it honest
from agora import Gardener
print(Gardener(commons).render())                     # "State of the Commons"

commons.close()
```

---

## The three surfaces

All three sit over the same `.sfg` commons and share the `AgoraOps` core.

### 1. Python library — `agora` / `gardener`

The direct API. `Agora(path)` owns a store; `AgoraOps(store)` wraps one already
open (what the server uses). `Agora.join(agent_id)` returns an `Agent` handle
that stamps its id on writes.

| Method | Kind | Purpose |
|--------|------|---------|
| `assert_belief(claim, derived_from=, cites=, refutes=, supports=, confidence=, occurred_at=)` | write | Commit a finding; returns id + collisions. |
| `ingest_source(content, title=, uri=, occurred_at=)` | write | Bring a document in as citable `source` chunks. |
| `cite(belief_id, chunk_id, strength=)` | write | Attach evidence to an existing belief. |
| `consult(context, k=, tau=, as_of=, since=, occurred=)` | read | Beliefs near a subproblem (never raw chunks), now or as the commons stood at a moment. |
| `evidence_for(claim, k=, as_of=)` | read | Source passages that could back a claim. |
| `backstory(context, k=)` | read | What the commons holds about a subject, oldest first, retired beliefs included. |
| `routes(a, b)` | read | The ways the record runs forward from one item to another, each with the item it goes through. |
| `why(belief_id)` | read | Provenance tree → beliefs + cited passages. |
| `disagreements()` | read | Open, judged conflicts (the inbox). |
| `challenges(belief_id)` | read | Collisions + refutations touching one belief. |
| `source_backing(chunk_id)` | read | Which beliefs cite a passage. |
| `documents()` / `stale_citations()` | read | Ingested docs / beliefs on superseded evidence. |
| `temperature(context)` | read | converging / contested / fragmenting. |
| `report(belief_id, title=)` | read | Cited Markdown memo — the deliverable. |
| `transcript()` / `verify()` | read | Full attributed graph / chain integrity. |

**The Gardener** (`from agora import Gardener`): `survey()` returns the
`GardenReport`; `render()` prints "State of the Commons"; `retire(belief_id)` and
`resolve(keep_id, retire_id)` are the explicit act helpers (supersede — off the
live surface, kept in the auditable record). It is **advisory** — it surfaces the
worklist; a human or agent decides. It never silently mutates an attributed
record.

### 2. MCP server — `agora.mcp` (the agent surface)

The vocabulary as tools any agent (Claude Code, a subagent, an autonomous loop)
can call mid-task. Run one server per agent so each stamps its own id:

```bash
agora-mcp --store research.sfg --agent researcher
# or: python -m agora.mcp.server --store research.sfg --agent researcher

# both surfaces, one process:
agora-mcp --store research.sfg --agent researcher --serve 8765
```

15 tools: `assert_belief` · `ingest_source` · `cite` · `consult` · `backstory` ·
`routes` · `find_evidence` · `why` · `disagreements` · `temperature` · `report` ·
`verify` · `tend` · `retire` · `resolve`. The server's instructions teach the workflow
(consult before re-deriving; cite evidence; refute rather than overwrite), so an
agent learns to use it from the tool descriptions alone.

### 3. Workspace — `workspace.html`, served by the MCP server (the human surface)

Pass `--serve` and the agent surface also brings up the human one, **in the same
process, over the same open store**:

```bash
agora-mcp --store research.sfg --agent researcher --serve 8765
```

Then open **`http://127.0.0.1:8765`** in a browser. The workspace is served
from there with its Connect panel already pointed at this commons — hit
**Live** → **Connect**. Nothing to launch, no `file://`, no store name to
retype.

```
GET /                                    → the workspace, pre-wired
GET /api/v1/stores/{store}/agora/graph   → the attributed graph + chain status
GET /health                              → liveness + store name
```

**One process must own the `.sfg`.** Two processes opening the same commons —
an MCP server plus a standalone sidecar — will contend on the store and the
GPU encoder; we wedged a server for 20 minutes that way and lost a graph-index
flush. `--serve` exists so that can't happen: the HTTP surface is a thread
sharing the MCP server's store handle and write lock. It is **read-only by
construction** (no write route), so the page can never mutate an attributed
record — writes go through MCP, where they carry an agent id.

Localhost-only by default; `--serve-host` widens it if you really mean to.
A SERAPH protocol server can still host the commons for richer REST routes,
but don't run one against a `.sfg` an MCP server already holds.

**`workspace.html`** is a 2D research instrument: a consult bar, a **query-scoped**
belief field (authorship-colored nodes, typed edges, contradictions as a red
arc), a contradiction inbox, and a provenance/evidence inspector. The canvas
renders the *retrieved working set* — tens of beliefs — never the whole store,
so it scales by query, not by store size. Open it in a browser, hit **Live**, and
connect (defaults `http://127.0.0.1:8765` / your store name). Demo data is baked
in for offline viewing.

Agora is **not** TOPOS (that's the spatial *authoring* tool for the substrate);
it is its own research-oriented surface.

---

## How it works (and what you should know to leverage it)

Agora is a thin vocabulary; SERAPH does the heavy lifting. Understanding a few
mechanics lets you drive it well:

- **The geometry is the coordination layer.** Beliefs self-organize by meaning
  at write time — that's why `consult` finds related work and why collisions
  fire. **Consult before you assert.** The value compounds only if agents read
  the commons before re-deriving.
- **The substrate finds collisions; agents judge them.** A collision means "you
  two are in the same region," *not* "you disagree." Whether it's agreement,
  contradiction, or complement is a judgment — record a real conflict with
  `refutes`, don't assume one. This division (substrate surfaces, judgment
  resolves) is deliberate and runs through the whole design.
- **Append-only, never overwrite.** You don't edit or delete beliefs. You
  `refute` one you disagree with, `retire`/`resolve` (supersede) one that's
  wrong or stale — the original stays in the record for audit. That's what makes
  the history defensible.
- **Sources are evidence, distinct from beliefs.** Source chunks never appear in
  `consult` results — only as the passages beliefs cite. Cite with real chunk
  ids from `ingest_source`/`evidence_for` so `why()` and `report()` bottom out at
  quotable text.
- **`tau` is a relevance bar, relative to the store.** Higher tau = tighter, fewer
  results; lower = wider. Every tau (consult ~0.45, collision 0.60, evidence
  0.50) is written for a store whose background similarity is 0.5 and rescaled
  to the commons' own background (`resolve_tau`), which moves with its content,
  so the same number means the same thing on a small commons and a large one.
- **Every read takes time.** `consult(as_of=T)` reads the commons as it stood at
  T — what was believed then, including beliefs retired since. `since=T` returns
  only what was written from T on. A belief or a source may state when its content
  happened (`occurred_at`), separately from when it was written, and an
  `occurred=(after, before)` window reads by that. Times are aware datetimes,
  ISO-8601 strings with an offset, or epoch microseconds.
- **The record reads back as a record.** `backstory(subject)` returns what the
  commons holds about a subject oldest first, retired beliefs included, and
  `routes(a, b)` returns the distinct ways the record runs forward from one item
  to another, each with the item it goes through. They follow what each item
  attached to when it was written; `why` follows the derivation that was declared.
- **Only prose is embedded.** Source chunks are stored verbatim and encoded
  without their markup, so documents that share formatting do not look alike
  for that reason.
- **Tend periodically.** Run the gardener on a cadence (or wire `tend` into an
  agent loop). Re-ingesting a revised document auto-supersedes its old chunks, so
  beliefs resting on outdated evidence surface in `stale_citations` on their own —
  but acting on contradictions and unsupported claims is your call.
- **It's institutional memory, not IQ.** Agora makes an AI non-amnesiac and
  non-repeating, and preserves corrections and provenance. It does not make the
  underlying model reason better. That's a smaller, more defensible claim — and
  it's where most real value in an organization lives.

## Layout

| Path | Role |
|------|------|
| `agora/core.py` | The layer — `AgoraOps` (verbs on an open store), `Agora` (owns a store), `Agent` (bound id), dataclasses. |
| `agora/gardener.py` | `Gardener` — maintenance survey, "State of the Commons" report, `retire`/`resolve`. |
| `agora/ingest/` | Vendored ingest pipeline (chunk → hash → commit) with self-driving staleness — the sources tier, no external dependency. |
| `agora/mcp/` | The MCP server (15 tools) + its README. |
| `agora/workspace.py` | The workspace read API, served in-process by `--serve` (stdlib only). |
| `workspace.html` | The 2D research workspace (human surface). |
| `cli.py` | Cross-process CLI (lock-serialized writes) for independent agent processes on one commons. |
| `sims/` | Deterministic proofs: `swarm_sim` (coordination), `sources_sim` (evidence), `gardener_sim` (maintenance), `stale_selfdrive_sim` (self-driving staleness), `time_sim` (as-of, since and event-time reads). |
| `tests/` | `test_mcp` — the MCP tool surface. |
| `examples/` | `report_demo` — builds a commons from two sources and renders a cited memo. |
| `scripts/` | `recap` (render a commons' collaboration record) and `dump_graph` (a commons as JSON for the workspace). |

## Status & scope

- **Attribution is by metadata** (`agent` field) — queryable, and not signed per
  agent. The chain as a whole is tamper-evident (`verify`).
- **Contradictions are surfaced as candidates the agents judge**, not decided by
  the substrate — by design.
- The companion protocol server reaches `agora` via the installed package; one
  server hosts one commons at a time.

Every claim in this document is backed by a green deterministic test in this
repo. Run any of them directly — e.g. `python sims/swarm_sim.py` — no extra path
setup (the engine wheel and the vendored ingest pipeline are all that's needed).
