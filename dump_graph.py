"""Dump a commons as JSON (beliefs, edges, disagreements) for the workspace seed."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agora import Agora  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     sys.argv[1] if len(sys.argv) > 1 else "live_swarm.sfg")


def main():
    c = Agora(STORE)
    t = c.transcript()
    dis = c.disagreements()
    sources = []
    for d in c.documents():
        for cid in d.chunk_ids:
            s = c._source(cid)
            if s:
                sources.append({
                    "id": s.id, "doc_id": s.doc_id, "doc_title": s.doc_title,
                    "heading": s.heading_path[-1] if s.heading_path else "",
                    "passage": s.passage,
                })
    out = {
        "beliefs": t["beliefs"],
        "sources": sources,
        "edges": t["edges"],
        "chain_valid": t["chain_valid"],
        "disagreements": [
            {"by_agent": d.by_agent, "refutes_agent": d.to_agent,
             "counter_id": d.from_id, "counter_claim": d.from_claim,
             "target_id": d.to_id, "target_claim": d.to_claim}
            for d in dis
        ],
    }
    print(json.dumps(out, ensure_ascii=False))
    c.close()


if __name__ == "__main__":
    main()
