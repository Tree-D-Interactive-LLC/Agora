"""Manifest-tracked ingest self-drives staleness (no manual supersede).

Ingest a document, cite a passage, then re-ingest a REVISED version under the
same document_id. The prior chunks are superseded automatically, so the belief
that cited one now surfaces in stale_citations() — the maintenance loop runs
itself.
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stale_test.sfg")

V1 = """# Lab note: assay results

## Binding affinity
The first assay measured a dissociation constant of roughly 40 nanomolar for the
lead compound against the target receptor, indicating moderate binding affinity
under the tested buffer conditions and temperature. The measurement was taken in
triplicate with good agreement across replicates.

## Selectivity
Counter-screening against three related receptors showed at least tenfold weaker
binding, suggesting the lead compound is reasonably selective for the intended
target rather than promiscuous across the receptor family.
"""

V2 = """# Lab note: assay results (revised)

## Binding affinity
A repeat assay with a corrected calibration standard measured a dissociation
constant of roughly 400 nanomolar for the lead compound — an order of magnitude
weaker than the initial estimate, indicating only weak binding affinity under
the tested conditions. The earlier 40 nanomolar figure is now believed to have
been an artefact of a mis-calibrated reference.

## Selectivity
With the corrected affinity, the counter-screen still shows the compound favours
the intended target, but the selectivity window is narrower than first reported.
"""


def main():
    c = Agora(STORE, reset=True)

    print("1. ingest v1 + cite a passage")
    d1 = c.ingest_source(V1, title="Lab note", document_id="labnote")
    print(f"   v1 status={d1.status} chunks={d1.n_chunks}")
    chunk = d1.chunk_ids[0]
    b, _ = c.assert_belief(
        "researcher", "The lead compound binds the target with ~40 nM affinity.",
        cites=[chunk])
    assert not c.stale_citations(), "nothing should be stale yet"
    print("   cited; stale_citations empty (fresh evidence)")

    print("2. re-ingest a REVISED v1 under the same document_id (no manual supersede)")
    d2 = c.ingest_source(V2, title="Lab note", document_id="labnote")
    print(f"   v2 status={d2.status} chunks={d2.n_chunks}")
    assert d2.status == "updated", "re-ingest of changed content should be an update"

    print("3. the belief now rests on superseded evidence — surfaced automatically")
    stale = c.stale_citations()
    for st in stale:
        print(f"   ⚠ [{st['belief'].agent}] “{st['belief'].claim[:52]}” "
              f"cites superseded {st['chunk_id'][:8]} in “{st['doc_title']}”")
    assert stale and stale[0]["belief"].id == b, "re-ingest must self-drive staleness"

    ok, failing = c.verify()
    print(f"\n   verify(): chain_valid={ok} failing={failing}")
    assert ok

    c.close()
    print("\n✅ manifest-tracked ingest self-drives staleness — revised document "
          "superseded its old chunks; the dependent belief surfaced with no manual step.")


if __name__ == "__main__":
    main()
