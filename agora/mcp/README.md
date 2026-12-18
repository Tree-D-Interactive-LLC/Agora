# Agora MCP

Agora — research reinforcement memory — as agent-callable MCP tools. Any agent
(Claude Code, a subagent, an autonomous loop) can contribute to and read from a
shared, attributed, contradiction-aware, evidence-cited commons: the memory that
*can't lie to itself*.

This is the agent-facing surface. The [workspace](../../workspace.html) is the
human-facing one; both read the same `.sfg` commons through the same `AgoraOps`.

## Tools

| Tool | Kind | What it does |
|------|------|--------------|
| `assert_belief` | write | Commit a finding, attributed. Link `derived_from` / `cites` / `refutes` / `supports`. Returns collisions (others in the same region). |
| `ingest_source` | write | Bring a document in as citable source passages (chunked by section). |
| `cite` | write | Attach a source passage to an existing belief. |
| `consult` | read | What the commons already knows near a subproblem — call before re-deriving. Beliefs only. `as_of` reads it as it stood at a moment; `since` returns only what is new. |
| `backstory` | read | What the commons holds about a subject, oldest first — how the question developed, retired beliefs included. |
| `routes` | read | How one belief led to another: the ways the record runs forward between them, each with the item it goes through. |
| `find_evidence` | read | Source passages that back (or contradict) a claim — "show me the passage". |
| `why` | read | A conclusion's full provenance: derivation across agents, source passages at the leaves. |
| `disagreements` | read | Every open, judged conflict (refutes edges), attributed — the contradiction inbox. |
| `temperature` | read | Converging / contested / fragmenting on a topic. |
| `report` | read | Render a conclusion + provenance as a cited Markdown memo — the deliverable. |
| `verify` | read | Re-verify the tamper-evident chain. |
| `tend` | read | Maintenance pass — the "State of the Commons" health report (contradictions, stale evidence, duplicates, unsupported, load-bearing). Advisory. |
| `retire` | write | Soft-forget a belief (supersede) — off the live surface, kept in the record. |
| `resolve` | write | Resolve a contradiction: keep one belief, retire the other. |

## Run

```bash
# opens/creates the commons; --agent stamps every belief this server asserts
agora-mcp --store /path/to/commons.sfg --agent researcher
# or: python -m agora.mcp.server --store /path/to/commons.sfg --agent researcher
```

Requires only the SERAPH engine wheel (`seraph-db-onnx`); `ingest_source`'s
chunker is vendored in (`agora/ingest/`). Frame-log writes are durable on commit;
the commons persists across restarts.

## Register with a client

After `pip install`, the `agora-mcp` console script is on PATH — no `cwd` or
`PYTHONPATH` wiring needed:

```jsonc
{
  "mcpServers": {
    "agora": {
      "command": "agora-mcp",
      "args": ["--store", "D:/research/commons.sfg", "--agent", "researcher"]
    }
  }
}
```

One server per agent (each with its own `--agent`) gives a multi-agent commons
where every belief is attributed; or share one server and pass `agent=` per
`assert_belief` call.

## Scope

For **contested** knowledge — research, diligence, analysis — where being wrong
has consequences and it matters who concluded what, when, and on what basis. For
plain solo recall, the `seraph-memory` MCP (remember/recall) is the lighter tool.
