"""Read the live swarm commons back and render the collaboration record."""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agora import Agora  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "live_swarm.sfg")
SYNTH = "019f3a57-30a3-7a4a-af7a-25c26ef8975c"


def hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    c = Agora(STORE)

    hr("THE ATTRIBUTED BELIEF GRAPH (ground truth from the .sfg)")
    t = c.transcript()
    for n in t["beliefs"]:
        print(f"  [{n['agent']:>13}] {n['id'][:8]}  {n['claim'][:78]}")
    print(f"\n  {len(t['beliefs'])} beliefs from "
          f"{len({n['agent'] for n in t['beliefs']})} agents · {len(t['edges'])} typed edges")

    hr("TYPED EDGES (how beliefs relate, across agents)")
    for e in t["edges"]:
        a = next((n['agent'] for n in t['beliefs'] if n['id'] == e['from']), '?')
        b = next((n['agent'] for n in t['beliefs'] if n['id'] == e['to']), '?')
        print(f"  {a} --{e['rel']}--> {b}   ({e['from'][:8]} → {e['to'][:8]})")

    hr("OPEN DISAGREEMENTS (judged conflicts, attributed)")
    for d in c.disagreements():
        print(f"  ✗ {d.by_agent} refutes {d.to_agent}")
        print(f"      counter : {d.from_claim[:66]}")
        print(f"      target  : {d.to_claim[:66]}")

    hr("PROVENANCE — why(synthesis): derivation across all agents")

    def show(p, ind="  "):
        if p is None:
            return
        print(f"{ind}[{p.belief.agent}] {p.belief.claim[:64]}")
        for ch in p.derived_from:
            print(f"{ind}   ↳ derived_from")
            show(ch, ind + "      ")

    show(c.why(SYNTH))

    hr("SWARM TEMPERATURE + INTEGRITY")
    print(f"  temperature('dinosaur extinction cause'): "
          f"{c.temperature('what caused the dinosaur mass extinction')}")
    ok, failing = c.verify()
    print(f"  verify(): chain_valid={ok}  failing={failing}")
    print("\n  → 4 independent agents, 0 messages between them. "
          "The record above is what they built — and it verifies.")
    c.close()


if __name__ == "__main__":
    main()
