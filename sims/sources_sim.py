"""Sources tier — evidence-backed provenance, proven deterministically (no LLM).

Ingests a real multi-section document, cites a specific passage, and verifies:
  1. Ingest    — a document becomes `source` chunks with heading paths; documents() lists it.
  2. Suggest   — evidence_for() surfaces the relevant passage geometrically.
  3. Cite      — a belief cites a passage; why() bottoms out at that quotable evidence.
  4. Backing   — source_backing() reports which claims a passage supports.
  5. Hygiene   — consult() returns beliefs only, never raw chunks, in a chunk-heavy store.
  6. Stale     — superseding a cited source flags the belief that rests on it.
  Plus: verify() green throughout.
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources_test.sfg")

DOC = """# Schulte et al. (2010): The Chicxulub Impact at the Cretaceous–Paleogene Boundary

## Abstract
The Cretaceous–Paleogene (K–Pg) boundary ~66 million years ago records one of
the largest mass extinctions in Earth history. A wealth of stratigraphic,
geochemical, and mineralogical evidence links the extinction to the impact of a
~10 km asteroid at Chicxulub on the Yucatán Peninsula. This review synthesises
the global impact-ejecta layer, the iridium anomaly, and the environmental
mechanisms that drove the biotic collapse across marine and terrestrial realms.

## The iridium anomaly
A thin, globally distributed layer of iridium-enriched clay marks the K–Pg
boundary in more than a hundred sites worldwide. Iridium is strongly depleted in
Earth's crust but comparatively abundant in chondritic asteroids, so the sharp
enrichment at the boundary is a chemical fingerprint of extraterrestrial
material. The concentration and global synchrony of the anomaly are difficult to
reconcile with a purely terrestrial source and point to a single large impact.

## Impact winter and photosynthesis collapse
The impact vaporised sulfate-rich target rocks and lofted dust and sulfate
aerosols into the stratosphere. These particles blocked incoming sunlight for
months to years, driving a severe global cooling known as an impact winter.
The abrupt reduction in light collapsed photosynthesis in the oceans and on
land, crashing primary production at the base of the food web and starving the
ecosystems that supported non-avian dinosaurs and much marine plankton.

## Relationship to Deccan Traps volcanism
The Deccan Traps flood-basalt eruptions in India were active across the same
interval and released large volumes of carbon dioxide and sulfur dioxide over
hundreds of thousands of years. Some workers argue this volcanism stressed the
biosphere before and after the impact. The prevailing synthesis treats the
Chicxulub impact as the proximate trigger acting on an already volcanically
stressed world, rather than either cause acting alone.
"""


def hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    c = Agora(STORE, reset=True)

    hr("1 — INGEST: a document becomes source chunks")
    doc = c.ingest_source(DOC, title="Schulte et al. 2010",
                          uri="doi:10.1126/science.1177265")
    print(f"  doc_id={doc.doc_id!r}  status={doc.status}  chunks={doc.n_chunks}")
    docs = c.documents()
    assert len(docs) == 1 and docs[0].n_chunks >= 2, "expected one multi-chunk document"
    # locate the dedicated "iridium anomaly" section among the chunks
    iridium = None
    for cid in doc.chunk_ids:
        s = c._source(cid)
        if s and s.heading_path and "iridium" in s.heading_path[-1].lower():
            iridium = s; break
    assert iridium is not None, "expected an iridium-anomaly section chunk"
    print(f"  documents(): {docs[0].doc_title} · {docs[0].n_chunks} chunks")
    print(f"  iridium chunk {iridium.id[:8]}  section={iridium.heading_path}")

    hr("2 — SUGGEST: evidence_for finds the passage geometrically")
    ev = c.evidence_for("iridium layer at the K-Pg boundary from an asteroid", k=4)
    print(f"  evidence_for → {len(ev)} source passages:")
    for s in ev:
        print(f"    ({s.score:.3f}) {s.heading_path} — {s.text[:56].strip()}…")
    assert any(s.id == iridium.id for s in ev), "iridium passage should be suggested"

    hr("3 — CITE: a belief rests on that passage; why() shows the evidence")
    bid, _ = c.assert_belief(
        "researcher",
        "The iridium anomaly at the K–Pg boundary is direct evidence of an extraterrestrial impact.",
        cites=[iridium.id])
    prov = c.why(bid)
    print(f"  belief {bid[:8]} — why():")
    print(f"    [{prov.belief.agent}] {prov.belief.claim[:60]}")
    for s in prov.cites:
        print(f"      ↳ cites  {s.doc_title} · {s.heading_path[-1]}")
        print(f"               “{s.passage[:96].strip()}…”")
    assert prov.cites and prov.cites[0].id == iridium.id, "provenance must reach the passage"

    hr("4 — BACKING: what a passage supports")
    back = c.source_backing(iridium.id)
    print(f"  source_backing(iridium) → {len(back)} claim(s): "
          f"{[b.agent for b in back]}")
    assert back and back[0].id == bid

    hr("5 — HYGIENE: consult returns beliefs only, never raw chunks")
    # add a few more beliefs so the belief population is real next to the chunks
    c.assert_belief("researcher", "Impact winter collapsed photosynthesis and crashed food webs.")
    c.assert_belief("skeptic", "Deccan Traps volcanism stressed the biosphere independently of any impact.")
    hits = c.consult("what drove the end-Cretaceous mass extinction", k=6, tau=0.35)
    kinds_ok = all(c._belief(h.id) is not None for h in hits)
    leaked = [h for h in hits if c._source(h.id) is not None]
    print(f"  consult → {len(hits)} results, all beliefs={kinds_ok}, source leaks={len(leaked)}")
    print(f"    agents: {sorted({h.agent for h in hits})}")
    assert kinds_ok and not leaked, "consult must not leak source chunks"
    assert len(hits) >= 1

    hr("6 — STALE: superseding cited evidence flags the dependent belief")
    c.store.supersede(iridium.id)  # e.g. the passage was revised out on re-ingest
    stale = c.stale_citations()
    print(f"  stale_citations → {len(stale)} belief(s) resting on outdated evidence:")
    for st in stale:
        print(f"    ⚠ [{st['belief'].agent}] cites superseded {st['chunk_id'][:8]} "
              f"in “{st['doc_title']}”")
    assert stale and stale[0]["belief"].id == bid

    ok, failing = c.verify()
    print(f"\n  verify(): chain_valid={ok}  failing={failing}")
    assert ok

    c.close()
    print("\n✅ sources tier green — evidence-backed provenance, suggestion, "
          "backing, hygiene, and staleness all verified.")


if __name__ == "__main__":
    main()
