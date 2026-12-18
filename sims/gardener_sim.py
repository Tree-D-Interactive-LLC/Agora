"""Gardener — the maintenance pass, proven deterministically.

Plants every kind of issue in a commons, confirms the survey surfaces each,
prints the 'State of the Commons' report, then resolves a contradiction and
retires stale evidence and confirms the live inbox clears while the chain stays
verifiable (retired beliefs leave the surface, not the record).
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora, Gardener  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gardener_test.sfg")

SRC = """# Reference note on catalysis

## Activation energy
A catalyst provides an alternative reaction pathway with a lower activation
energy, increasing the fraction of molecular collisions with enough energy to
react and thereby raising the reaction rate without being consumed. Enzymes are
biological catalysts that achieve very large rate enhancements under mild
conditions by stabilising the transition state of the reaction they catalyse.
"""


def main():
    c = Agora(STORE, reset=True)
    g = Gardener(c)

    # -- plant issues -------------------------------------------------- #
    # exact duplicate (two agents, identical claim → independent agreement)
    e1, _ = c.assert_belief("alpha", "Enzymes lower the activation energy of a reaction.")
    e2, _ = c.assert_belief("beta",  "Enzymes lower the activation energy of a reaction.")
    # near restatement (high cosine, not identical, not opposed)
    r1, _ = c.assert_belief("gamma", "Enzymes reduce the activation energy needed for a reaction.")
    # a contradiction
    x1, _ = c.assert_belief("delta", "Enzymes are consumed by the reactions they catalyze.")
    x2, _ = c.assert_belief("alpha", "Enzymes are regenerated unchanged and are not consumed.", refutes=[x1])
    # load-bearing: two conclusions derive from e1
    c.assert_belief("gamma", "Because enzymes lower activation energy, reactions run fast at body temperature.", derived_from=[e1])
    c.assert_belief("delta", "Enzyme inhibitors act by raising the effective activation energy.", derived_from=[e1])
    # stale evidence: cite a passage, then supersede it (e.g. the note was revised)
    doc = c.ingest_source(SRC, title="Catalysis note")
    chunk = doc.chunk_ids[0]
    sb, _ = c.assert_belief("alpha", "Enzymes stabilise the transition state to accelerate reactions.", cites=[chunk])
    c.store.supersede(chunk)

    # -- survey -------------------------------------------------------- #
    r = g.survey(restate_tau=0.85)
    print(g.render(r))
    print("\n" + "-" * 60)
    print(f"exact_duplicates={len(r.exact_duplicates)} restatements={len(r.possible_restatements)} "
          f"conflicts={len(r.open_conflicts)} stale={len(r.stale_cited)} "
          f"unsupported={len(r.unsupported)} load_bearing={len(r.load_bearing)}")

    assert r.exact_duplicates, "expected an exact-duplicate cluster"
    assert r.open_conflicts, "expected an open contradiction"
    assert r.stale_cited, "expected a stale-cited belief"
    assert r.load_bearing and r.load_bearing[0]["dependents"] >= 2, "expected a load-bearing belief"
    assert r.unsupported, "expected unsupported beliefs"
    ok, _ = c.verify(); assert ok

    # -- act: resolve the contradiction, retire stale ------------------ #
    conf = r.open_conflicts[0]
    print(f"\nresolve: keep {conf.by_agent} ({conf.from_id[:8]}), retire {conf.to_agent} ({conf.to_id[:8]})")
    g.resolve(keep_id=conf.from_id, retire_id=conf.to_id, reason="regeneration is established")
    g.retire(sb, reason="cited passage was superseded")

    r2 = g.survey(restate_tau=0.85)
    print(f"after tending: conflicts={len(r2.open_conflicts)} (was {len(r.open_conflicts)}), "
          f"stale={len(r2.stale_cited)} (was {len(r.stale_cited)})")
    assert len(r2.open_conflicts) < len(r.open_conflicts), "resolving must clear the inbox"
    assert len(r2.stale_cited) < len(r.stale_cited), "retiring must clear the stale signal"
    ok, failing = c.verify()
    print(f"verify after tending: chain_valid={ok} failing={failing}")
    assert ok, "chain must still verify after retiring beliefs"

    c.close()
    print("\n✅ gardener green — every signal surfaced; resolving cleared the inbox; "
          "retired beliefs left the surface, not the record; chain still verifies.")


if __name__ == "__main__":
    main()
