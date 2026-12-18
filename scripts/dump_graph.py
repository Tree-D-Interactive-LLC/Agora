"""Dump a commons as JSON (beliefs, sources, edges, disagreements) on stdout.

    python scripts/dump_graph.py <store.sfg> > graph.json

The output is the shape `workspace.html` loads as its data.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora  # noqa: E402


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/dump_graph.py <store.sfg>")
    store = sys.argv[1]
    if not os.path.exists(store):
        sys.exit(f"no such store: {store}")

    c = Agora(store)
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
