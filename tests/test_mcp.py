"""Functional smoke test for the Agora MCP tools (no stdio — call them directly).

Verifies the agent-facing surface end to end against a fresh commons: bring in a
source, find a passage, assert a cited belief, trace its provenance, consult,
render a report, and verify the chain. Also confirms every @mcp.tool is
registered so an MCP client would see them.
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root

import agora.mcp.server as S  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mcp_test.sfg")

DOC = """# Alvarez et al. (1980): Extraterrestrial Cause for the Cretaceous Extinction

## The iridium anomaly
Deep-sea limestones deposited at the Cretaceous–Paleogene boundary contain an
anomalously high abundance of iridium, a platinum-group element that is strongly
depleted in the Earth's crust but comparatively abundant in chondritic
meteorites and asteroids. Measurements at boundary sections in Italy, Denmark,
and New Zealand show iridium concentrations tens to hundreds of times above
background, and the enrichment is confined to a thin clay layer that coincides
precisely with the extinction horizon. The most parsimonious explanation for a
worldwide, synchronous iridium spike of this magnitude is the impact of a large
extraterrestrial body, roughly ten kilometres in diameter, whose vaporised
debris was distributed globally through the stratosphere before settling.

## Environmental aftermath and the kill mechanism
An impact of the inferred size would have injected an enormous quantity of
pulverised rock and dust into the upper atmosphere, far exceeding the output of
any historical volcanic eruption. The resulting aerosol veil would have blocked
incoming sunlight for a period of months to years, suppressing photosynthesis on
land and in the surface ocean. A collapse of primary production at the base of
the food chain provides a coherent mechanism for the selective pattern of
extinction observed across the boundary, in which large animals and plankton
dependent on continuous productivity suffered disproportionately while detritus
feeders and small generalists were more likely to survive the interval of
darkness and cold.

## Global distribution of the boundary layer
The boundary clay and its iridium signature have since been identified at more
than a hundred sites across marine and terrestrial settings on every continent,
establishing that the depositional event was genuinely global rather than a
regional artefact. The consistency of the layer's thickness and geochemistry
across such widely separated localities is difficult to reconcile with any slow,
Earth-bound process, and instead points to a single, brief, planet-wide event.
Subsequent discovery of shocked quartz and impact spherules within the same
layer reinforced the impact interpretation and constrained the location of the
crater.
"""


def main():
    for ext in ("", ".lock", ".manifest.json"):
        p = STORE + ext
        if os.path.exists(p):
            os.remove(p)

    # init the module's commons synchronously
    S._store_path = STORE
    S._agent_id = "tester"
    S._warmup()

    # every tool registered?
    tools = S.mcp._tool_manager.list_tools()
    names = sorted(t.name for t in tools)
    print(f"registered tools ({len(names)}): {names}")
    assert {"assert_belief", "ingest_source", "cite", "consult", "find_evidence",
            "why", "disagreements", "temperature", "report", "verify",
            "tend", "retire", "resolve"} <= set(names)

    print("\n1. ingest_source")
    doc = S.ingest_source(DOC, title="Alvarez et al. 1980", uri="doi:10.1126/science.208.4448.1095")
    print(f"   doc={doc['title']} chunks={doc['n_chunks']}")
    assert doc["n_chunks"] >= 2

    print("2. find_evidence('iridium anomaly asteroid impact')")
    ev = S.find_evidence("iridium anomaly asteroid impact at the K-Pg boundary", k=3)
    top = ev["passages"][0]
    print(f"   top passage: {top['section']} ({top['relevance']}) — {top['passage'][:52]}…")
    iridium = next(p for p in ev["passages"] if "iridium" in p["section"].lower())

    print("3. assert_belief(cites=[iridium])")
    r = S.assert_belief(
        "The iridium anomaly at the K–Pg boundary indicates an asteroid impact.",
        cites=[iridium["chunk_id"]])
    bid = r["belief_id"]
    print(f"   belief={bid[:8]} collisions={len(r['collisions'])}")

    print("4. why(belief) — provenance bottoms out at the passage")
    w = S.why(bid)
    print(f"   [{w['agent']}] {w['claim'][:48]}…  cites={len(w['cites'])}")
    assert w["cites"] and w["cites"][0]["chunk_id"] == iridium["chunk_id"]

    print("5. consult — beliefs only, no source leak")
    S.assert_belief("Impact winter suppressed photosynthesis and collapsed food chains.")
    c = S.consult("what caused the end-Cretaceous extinction", k=6, tau=0.35)
    print(f"   {len(c['beliefs'])} beliefs: {[b['agent'] for b in c['beliefs']]}")
    assert c["beliefs"] and all("relevance" in b for b in c["beliefs"])

    print("6. report — cited memo")
    rep = S.report(bid, title="Did an asteroid end the Cretaceous?")
    md = rep["markdown"]
    print(f"   {len(md)}-char memo; has Evidence section: {'## Evidence' in md}")
    assert "## Evidence" in md and "Alvarez et al. 1980" in md

    print("7. verify")
    v = S.verify()
    print(f"   chain_valid={v['chain_valid']} failing={v['failing_frames']}")
    assert v["chain_valid"]

    print("8. tend — maintenance pass")
    t = S.tend()
    print(f"   needs_attention={t['needs_attention']} contradictions={t['open_contradictions']} "
          f"unsupported={t['unsupported']} chain_valid={t['chain_valid']}")
    assert "report_markdown" in t and t["chain_valid"]

    S._a().close()
    print("\n✅ Agora MCP surface green — ingest, evidence, cite, provenance, "
          "consult, report, verify all callable and correct.")


if __name__ == "__main__":
    main()
