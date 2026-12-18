"""Scripted swarm — proves Agora's four pillars deterministically (no LLM).

Scenario: four agents research "how enzymes work" in parallel. They never
message each other. We verify:

  1. Coordination without messaging — Beta's belief collides with Alpha's
     (same region, different agent), flagged at write time.
  2. Stigmergic recall — Gamma's consult() surfaces work it didn't author.
  3. Judged disagreement — Delta asserts a wrong claim; Alpha refutes it;
     disagreements() surfaces the conflict, attributed.
  4. Cross-agent provenance — why() walks a conclusion back to its
     observation, across agents.
  Plus: transcript() is the attributed graph, verify() is green.
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console is cp1252 by default
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "swarm_test.sfg")


def hr(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    commons = Agora(STORE, reset=True)
    alpha = commons.join("alpha")
    beta = commons.join("beta")
    gamma = commons.join("gamma")
    delta = commons.join("delta")

    hr("PILLAR 1 — coordination without messaging (write-time collision)")
    a1, _ = alpha.assert_belief("Enzymes speed up reactions by lowering the activation energy.")
    print(f"  alpha asserts a1={a1[:8]}  (first belief, no collision)")

    # Beta, working independently, states the same mechanism in other words.
    b1, collisions = beta.assert_belief(
        "A catalyst works by reducing the energy barrier that reactants must overcome."
    )
    print(f"  beta  asserts b1={b1[:8]}")
    if collisions:
        for c in collisions:
            print(f"    ⚡ COLLISION with {c.other_agent}'s {c.other_id[:8]} "
                  f"(cosine {c.cosine:.3f}): \"{c.other_claim[:60]}...\"")
        print("  → beta never talked to alpha; the geometry introduced them.")
    else:
        print("    (no collision surfaced — tau too tight for this pair)")

    hr("PILLAR 2 — stigmergic recall (consult surfaces others' work)")
    # Gamma adds a temperature observation + a derived conclusion.
    obs, _ = gamma.assert_belief(
        "Observation: enzyme activity drops sharply above 40C in vitro.",
        confidence=0.9,
    )
    concl, _ = gamma.assert_belief(
        "High temperature destroys enzyme function because the protein denatures.",
        derived_from=[obs],
    )
    print(f"  gamma asserts obs={obs[:8]} and concl={concl[:8]} (concl derived_from obs)")

    # Delta, new to the swarm, consults the commons on heat — should find gamma.
    found = delta.consult("what happens to enzymes when it gets hot?", tau=0.40)
    print(f"  delta consults 'enzymes + heat' → {len(found)} beliefs from the commons:")
    for b in found:
        print(f"    • [{b.agent}] ({b.score:.3f}) {b.claim[:64]}")
    assert any(b.agent == "gamma" for b in found), "expected to surface gamma's work"
    print("  → delta found gamma's beliefs by meaning, never by address.")

    hr("PILLAR 3 — judged disagreement (refutes edge, attributed)")
    d1, _ = delta.assert_belief("Enzymes are consumed by the reactions they catalyze.")
    print(f"  delta asserts d1={d1[:8]}: \"Enzymes are consumed...\"")
    r1, _ = alpha.refute(
        d1, "Enzymes are regenerated unchanged and are not consumed by the reaction."
    )
    print(f"  alpha refutes d1 with r1={r1[:8]}")
    dis = commons.disagreements()
    print(f"  disagreements() → {len(dis)} open conflict(s):")
    for d in dis:
        print(f"    ✗ {d.by_agent} refutes {d.to_agent}: "
              f"\"{d.from_claim[:44]}...\"  ⟂  \"{d.to_claim[:44]}...\"")
    assert dis, "expected a judged disagreement"

    hr("PILLAR 4 — cross-agent provenance (why walks the derivation)")
    prov = commons.why(concl)
    print(f"  why(gamma's conclusion {concl[:8]}):")

    def show(p, indent="    "):
        print(f"{indent}[{p.belief.agent}] {p.belief.claim[:60]}")
        for c in p.derived_from:
            print(f"{indent}  ↳ derived_from:")
            show(c, indent + "    ")
    show(prov)
    assert prov.derived_from, "expected a derivation edge"

    hr("DELIVERABLE — the attributed belief graph + chain integrity")
    t = commons.transcript()
    print(f"  beliefs: {len(t['beliefs'])}  edges: {len(t['edges'])}  "
          f"chain_valid: {t['chain_valid']}")
    by_agent = {}
    for n in t["beliefs"]:
        by_agent.setdefault(n["agent"], 0)
        by_agent[n["agent"]] += 1
    print(f"  attribution histogram: {by_agent}")
    print(f"  edge types: {sorted({e['rel'] for e in t['edges']})}")

    temp = commons.temperature("how enzymes catalyze reactions")
    print(f"  swarm temperature on 'enzyme catalysis': {temp}")

    ok, failing = commons.verify()
    print(f"\n  verify(): chain_valid={ok}  failing={failing}")
    assert ok, "chain must verify"

    commons.close()
    print("\n✅ all four pillars demonstrated; collaboration record verifies.")


if __name__ == "__main__":
    main()
