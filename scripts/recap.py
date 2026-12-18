"""Read a commons back and render the collaboration record.

    python scripts/recap.py <store.sfg> [--why BELIEF_ID] [--topic "CONTEXT"]

Prints the attributed belief graph, its typed edges and the open disagreements,
then verifies the chain. `--why` adds the derivation of one belief across every
agent; `--topic` adds the swarm temperature around a subject.
"""
import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402


def hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def main():
    ap = argparse.ArgumentParser(description="render a commons' collaboration record")
    ap.add_argument("store", help="path to the commons (.sfg)")
    ap.add_argument("--why", metavar="BELIEF_ID", help="show this belief's derivation")
    ap.add_argument("--topic", metavar="CONTEXT", help="show the swarm temperature around this")
    args = ap.parse_args()
    if not os.path.exists(args.store):
        ap.error(f"no such store: {args.store}")

    c = Agora(args.store)

    hr("THE ATTRIBUTED BELIEF GRAPH")
    t = c.transcript()
    for n in t["beliefs"]:
        print(f"  [{n['agent']:>13}] {n['id'][:8]}  {n['claim'][:78]}")
    agents = {n["agent"] for n in t["beliefs"]}
    print(f"\n  {len(t['beliefs'])} beliefs from {len(agents)} agents · "
          f"{len(t['edges'])} typed edges")

    hr("TYPED EDGES (how beliefs relate, across agents)")
    for e in t["edges"]:
        a = next((n["agent"] for n in t["beliefs"] if n["id"] == e["from"]), "?")
        b = next((n["agent"] for n in t["beliefs"] if n["id"] == e["to"]), "?")
        print(f"  {a} --{e['rel']}--> {b}   ({e['from'][:8]} → {e['to'][:8]})")

    hr("OPEN DISAGREEMENTS (judged conflicts, attributed)")
    for d in c.disagreements():
        print(f"  ✗ {d.by_agent} refutes {d.to_agent}")
        print(f"      counter : {d.from_claim[:66]}")
        print(f"      target  : {d.to_claim[:66]}")

    if args.why:
        hr(f"PROVENANCE — why({args.why[:8]}): derivation across all agents")

        def show(p, ind="  "):
            if p is None:
                return
            print(f"{ind}[{p.belief.agent}] {p.belief.claim[:64]}")
            for ch in p.derived_from:
                print(f"{ind}   ↳ derived_from")
                show(ch, ind + "      ")

        prov = c.why(args.why)
        if prov is None:
            print(f"  no belief {args.why}")
        show(prov)

    hr("INTEGRITY")
    if args.topic:
        print(f"  temperature({args.topic!r}): {c.temperature(args.topic)}")
    ok, failing = c.verify()
    print(f"  verify(): chain_valid={ok}  failing={failing}")
    c.close()


if __name__ == "__main__":
    main()
