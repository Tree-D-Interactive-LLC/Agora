"""Build a commons with evidence + reasoning, then generate a cited memo.

Two source documents → camp beliefs that cite them → a refutation → a synthesis
derived from both. `report(synthesis)` renders the whole attributed, verified
graph as a Markdown research memo with numbered citations.
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.path.join(HERE, "report_demo.sfg")
OUT_DIR = os.path.join(HERE, "deliverables")
OUT_MD = os.path.join(OUT_DIR, "extinction_memo.md")

DOC_IMPACT = """# Schulte et al. (2010): The Chicxulub Impact at the K–Pg Boundary

## The iridium anomaly
A thin, globally distributed layer of iridium-enriched clay marks the
Cretaceous–Paleogene boundary at more than a hundred sites worldwide. Iridium is
strongly depleted in Earth's crust but abundant in chondritic asteroids, so the
sharp, globally synchronous enrichment is a chemical fingerprint of a single
large extraterrestrial impact rather than a terrestrial source.

## Impact winter
The impact vaporised sulfate-rich target rocks and lofted dust and aerosols into
the stratosphere, blocking sunlight for months to years. The resulting global
cooling — an impact winter — collapsed photosynthesis on land and in the oceans,
crashing primary production at the base of the food web and starving the
ecosystems that supported non-avian dinosaurs.
"""

DOC_VOLC = """# Schoene et al. (2019): Deccan Traps Volcanism Across the K–Pg Boundary

## Eruption timing and degassing
High-precision dating shows the Deccan Traps flood-basalt eruptions in India
straddled the K–Pg boundary, with major pulses in the tens of thousands of years
before and after it. The eruptions released large volumes of carbon dioxide and
sulfur dioxide, driving climate swings and ocean acidification over hundreds of
thousands of years.

## A stressed biosphere
The prolonged volcanic degassing is argued to have stressed marine and
terrestrial ecosystems before the Chicxulub impact, lowering their resilience.
On this view the extinction reflects a biosphere already destabilised by
volcanism that the impact then pushed past a tipping point.
"""


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    c = Agora(STORE, reset=True)

    # 1. Evidence base — two papers.
    d_imp = c.ingest_source(DOC_IMPACT, title="Schulte et al. 2010",
                            uri="doi:10.1126/science.1177265")
    d_vol = c.ingest_source(DOC_VOLC, title="Schoene et al. 2019",
                            uri="doi:10.1126/science.aau2422")
    print(f"ingested: {d_imp.doc_title} ({d_imp.n_chunks} chunks), "
          f"{d_vol.doc_title} ({d_vol.n_chunks} chunks)")

    # 2. Pick supporting passages via geometric suggestion (cross-doc retrieval).
    imp_src = c.evidence_for("iridium anomaly impact winter asteroid", k=1)[0]
    vol_src = c.evidence_for("Deccan Traps degassing CO2 sulfur stressed biosphere", k=1)[0]
    print(f"impact evidence  → {imp_src.doc_title} · {imp_src.heading_path[-1]}")
    print(f"volcanism evidence → {vol_src.doc_title} · {vol_src.heading_path[-1]}")

    # 3. Camp beliefs, each citing its evidence.
    impactor, _ = c.assert_belief(
        "impactor",
        "The Chicxulub asteroid impact was the primary trigger of the end-Cretaceous extinction.",
        cites=[imp_src.id])
    vulcanist, _ = c.assert_belief(
        "vulcanist",
        "Deccan Traps volcanism had already stressed the biosphere before the impact.",
        cites=[vol_src.id])

    # 4. A live disagreement.
    c.assert_belief(
        "vulcanist",
        "Attributing the extinction to the asteroid alone is incomplete — the biosphere was volcanically primed.",
        refutes=[impactor])

    # 5. The synthesis, derived from both camps (and citing both lines of evidence).
    synthesis, _ = c.assert_belief(
        "synthesist",
        "The end-Cretaceous extinction is best explained as the Chicxulub impact acting as the "
        "proximate trigger on a biosphere already stressed by Deccan Traps volcanism — both forcings "
        "driving the same climate-collapse kill mechanism.",
        derived_from=[impactor, vulcanist],
        cites=[imp_src.id, vol_src.id])

    # 6. The deliverable.
    memo = c.report(synthesis,
                    title="What caused the end-Cretaceous mass extinction?")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(memo)

    print("\n" + "=" * 72)
    print(memo)
    print("=" * 72)
    print(f"\nwritten: {OUT_MD}")
    c.close()


if __name__ == "__main__":
    main()
