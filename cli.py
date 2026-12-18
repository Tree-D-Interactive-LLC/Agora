"""Agora CLI — lets independent agent processes drive one shared commons.

Every call serializes through a cross-process lock file (the engine opens
the .sfg without an exclusive lock, so concurrent writers must coordinate
here). Each invocation opens the store, does one op, closes. JSON on stdout
so an agent can parse it. One open+op+close is ~1 s on a GPU box, so a swarm
of independent agent processes can share one commons through this.

ONE PROCESS OWNS A .sfg AT A TIME. Never point a long-lived server (agora-mcp
--serve, a seraph_protocol sidecar) at a store that agents are driving
through this CLI — see agora/workspace.py for the incident that rule comes
from.

Usage:
  python cli.py consult       --store P "<context>" [--k N] [--tau T] [--exclude-agent A]
                              [--as-of T] [--since T]
  python cli.py backstory     --store P "<subject>" [--k N] [--as-of T] [--since T]
  python cli.py routes        --store P <from id or text> <to id or text> [--max N]
  python cli.py beliefs       --store P [--agent A]
  python cli.py assert        --store P --agent A ("<claim>" | --claim-file F)
                                [--derived-from id,id] [--supports id,id]
                                [--refutes id,id] [--cites chunk,chunk]
                                [--confidence 0.8]
  python cli.py ingest        --store P --file F --title "T" [--uri U]
  python cli.py documents     --store P
  python cli.py evidence      --store P "<claim>" [--k N] [--tau T]
  python cli.py cite          --store P <belief_id> <chunk_id> [--strength S]
  python cli.py why           --store P <belief_id>
  python cli.py challenges    --store P <belief_id>
  python cli.py disagreements --store P
  python cli.py temperature   --store P "<context>"
  python cli.py report        --store P <belief_id> [--title T] [--out F]
  python cli.py tend          --store P
  python cli.py verify        --store P
  python cli.py transcript    --store P
"""
import argparse
import json
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agora import Agora, Gardener  # noqa: E402


def _pid_alive(pid: int) -> bool:
    """Best-effort liveness check for the lock holder."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            h = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
            if h:
                k32.CloseHandle(h)
                return True
            return k32.GetLastError() == 5  # ERROR_ACCESS_DENIED: exists, not ours
        except Exception:
            return True  # can't tell — assume alive, never break a live lock
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class FileLock:
    """Cross-process spinlock via an O_CREAT|O_EXCL lock file.

    A lock whose holder PID is dead is broken immediately. A lock whose
    holder is alive is waited on up to `timeout` (default 15 min — a swarm
    of agents each doing ~1 s ops never gets near it), then broken loudly.
    """

    def __init__(self, path: str, timeout: float = 900.0):
        self.lockpath = path + ".lock"
        self.timeout = timeout
        self.fd = None

    def _holder(self) -> int:
        try:
            with open(self.lockpath, "r", encoding="utf-8") as fh:
                return int((fh.read() or "0").strip() or 0)
        except (OSError, ValueError):
            return 0

    def __enter__(self):
        start = time.time()
        last_check = 0.0
        while True:
            try:
                self.fd = os.open(self.lockpath, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                now = time.time()
                if now - last_check > 2.0:
                    last_check = now
                    pid = self._holder()
                    if pid and not _pid_alive(pid):
                        print(f"[cli] breaking stale lock held by dead pid {pid}",
                              file=sys.stderr)
                        try:
                            os.remove(self.lockpath)
                        except OSError:
                            pass
                        continue
                if now - start > self.timeout:
                    print(f"[cli] lock held >{self.timeout:.0f}s by pid "
                          f"{self._holder()}; breaking it", file=sys.stderr)
                    try:
                        os.remove(self.lockpath)
                    except OSError:
                        pass
                    continue
                time.sleep(0.15)

    def __exit__(self, *exc):
        if self.fd is not None:
            os.close(self.fd)
        try:
            os.remove(self.lockpath)
        except OSError:
            pass


def _emit(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _ids(s: str) -> list:
    return [x.strip() for x in (s or "").split(",") if x.strip()]


def _belief_row(b) -> dict:
    return {"id": b.id, "agent": b.agent, "claim": b.claim,
            "confidence": b.confidence, "score": round(b.score, 3)}


def _item_row(it) -> dict:
    """A belief or a source passage, as one row of a record."""
    if hasattr(it, "claim"):
        return {"id": it.id, "kind": it.kind, "agent": it.agent, "claim": it.claim,
                "written_at": it.timestamp, "occurred_at": it.occurred_at,
                "retired": it.superseded}
    return {"id": it.id, "kind": "source", "doc_title": it.doc_title,
            "passage": it.passage[:240], "written_at": it.timestamp,
            "occurred_at": it.occurred_at, "retired": it.superseded}


def _source_row(s, full: bool = True) -> dict:
    return {"chunk_id": s.id, "doc_title": s.doc_title,
            "section": s.heading_path[-1] if s.heading_path else "",
            "passage": s.passage if full else s.passage[:240],
            "relevance": round(s.score, 3)}


def _prov(p) -> dict:
    return {"id": p.belief.id, "agent": p.belief.agent, "claim": p.belief.claim,
            "confidence": p.belief.confidence,
            "derived_from": [_prov(c) for c in p.derived_from],
            "cites": [_source_row(s, full=False) for s in p.cites]}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_store(p):
        p.add_argument("--store", required=True)

    p = sub.add_parser("consult"); add_store(p)
    p.add_argument("context"); p.add_argument("--k", type=int, default=8)
    p.add_argument("--tau", type=float, default=0.45)
    p.add_argument("--exclude-agent", default=None)
    p.add_argument("--as-of", default=None,
                   help="read the commons as it stood then (ISO-8601 with an offset)")
    p.add_argument("--since", default=None, help="only what was written from then on")

    p = sub.add_parser("backstory"); add_store(p)
    p.add_argument("context"); p.add_argument("--k", type=int, default=20)
    p.add_argument("--as-of", default=None); p.add_argument("--since", default=None)

    p = sub.add_parser("routes"); add_store(p)
    p.add_argument("a", help="where the line starts: an id, or a description")
    p.add_argument("b", help="where it ends: an id, or a description")
    p.add_argument("--max", type=int, default=5)

    p = sub.add_parser("beliefs"); add_store(p)
    p.add_argument("--agent", default=None)

    p = sub.add_parser("assert"); add_store(p)
    p.add_argument("--agent", required=True)
    p.add_argument("claim", nargs="?", default=None)
    p.add_argument("--claim-file", default=None,
                   help="read the claim text from this file (avoids shell quoting)")
    p.add_argument("--derived-from", default="")
    p.add_argument("--supports", default="")
    p.add_argument("--refutes", default="")
    p.add_argument("--cites", default="", help="source chunk ids, comma-separated")
    p.add_argument("--confidence", type=float, default=1.0)
    p.add_argument("--occurred-at", default=None,
                   help="when the claim's content happened, if not now (ISO-8601 with an offset)")

    p = sub.add_parser("ingest"); add_store(p)
    p.add_argument("--file", required=True, help="markdown file to ingest")
    p.add_argument("--title", required=True)
    p.add_argument("--uri", default=None)
    p.add_argument("--occurred-at", default=None,
                   help="when the document's content happened, if not now")

    p = sub.add_parser("documents"); add_store(p)

    p = sub.add_parser("evidence"); add_store(p)
    p.add_argument("claim"); p.add_argument("--k", type=int, default=6)
    p.add_argument("--tau", type=float, default=0.50)
    p.add_argument("--as-of", default=None)

    p = sub.add_parser("cite"); add_store(p)
    p.add_argument("belief_id"); p.add_argument("chunk_id")
    p.add_argument("--strength", type=float, default=1.0)

    p = sub.add_parser("why"); add_store(p); p.add_argument("belief_id")
    p = sub.add_parser("challenges"); add_store(p); p.add_argument("belief_id")
    p = sub.add_parser("disagreements"); add_store(p)

    p = sub.add_parser("temperature"); add_store(p); p.add_argument("context")

    p = sub.add_parser("report"); add_store(p)
    p.add_argument("belief_id"); p.add_argument("--title", default=None)
    p.add_argument("--out", default=None, help="also write the memo to this file")

    p = sub.add_parser("tend"); add_store(p)

    # The gardener's explicit acts — supersede, never delete. Reserved for the
    # judge of a run (synthesizer/orchestrator), not for every agent.
    p = sub.add_parser("retire"); add_store(p)
    p.add_argument("belief_id"); p.add_argument("--reason", default="")
    p = sub.add_parser("resolve"); add_store(p)
    p.add_argument("keep_id"); p.add_argument("retire_id")
    p.add_argument("--reason", default="")

    p = sub.add_parser("verify"); add_store(p)
    p = sub.add_parser("transcript"); add_store(p)

    args = ap.parse_args()

    # One process on the store at a time, reads included.
    with FileLock(args.store):
        commons = Agora(args.store)
        try:
            if args.cmd == "consult":
                bs = commons.consult(args.context, k=args.k, tau=args.tau,
                                     exclude_agent=args.exclude_agent,
                                     as_of=args.as_of, since=args.since)
                _emit([_belief_row(b) for b in bs])

            elif args.cmd == "backstory":
                _emit([_item_row(it) for it in commons.backstory(
                    args.context, k=args.k, as_of=args.as_of, since=args.since)])

            elif args.cmd == "routes":
                _emit([{"through": _item_row(r.bridge) if r.bridge is not None else None,
                        "stretch": round(r.stretch, 3),
                        "steps": [_item_row(s) for s in r.steps]}
                       for r in commons.routes(args.a, args.b, args.max)])

            elif args.cmd == "beliefs":
                rows = []
                for bid in commons.belief_ids():
                    b = commons._belief(bid)
                    if b is None:
                        continue
                    if args.agent and b.agent != args.agent:
                        continue
                    rows.append({"id": b.id, "agent": b.agent, "claim": b.claim,
                                 "confidence": b.confidence, "timestamp": b.timestamp})
                rows.sort(key=lambda r: r["timestamp"])
                _emit(rows)

            elif args.cmd == "assert":
                claim = args.claim
                if args.claim_file:
                    with open(args.claim_file, "r", encoding="utf-8") as fh:
                        claim = fh.read().strip()
                if not claim:
                    print("error: give a claim or --claim-file", file=sys.stderr)
                    sys.exit(2)
                bid, cols = commons.assert_belief(
                    args.agent, claim,
                    derived_from=_ids(args.derived_from) or None,
                    supports=_ids(args.supports) or None,
                    refutes=_ids(args.refutes) or None,
                    cites=_ids(args.cites) or None,
                    confidence=args.confidence, occurred_at=args.occurred_at)
                _emit({"belief_id": bid,
                       "collisions": [{"other_agent": c.other_agent,
                                       "other_id": c.other_id,
                                       "other_claim": c.other_claim,
                                       "cosine": round(c.cosine, 3)} for c in cols]})

            elif args.cmd == "ingest":
                with open(args.file, "r", encoding="utf-8") as fh:
                    content = fh.read()
                doc = commons.ingest_source(content, title=args.title, uri=args.uri,
                                            occurred_at=args.occurred_at)
                _emit({"document_id": doc.doc_id, "title": doc.doc_title,
                       "n_chunks": doc.n_chunks, "chunk_ids": doc.chunk_ids,
                       "status": doc.status})

            elif args.cmd == "documents":
                _emit([{"document_id": d.doc_id, "title": d.doc_title,
                        "n_chunks": d.n_chunks, "chunk_ids": d.chunk_ids,
                        "status": d.status} for d in commons.documents()])

            elif args.cmd == "evidence":
                ss = commons.evidence_for(args.claim, k=args.k, tau=args.tau, as_of=args.as_of)
                _emit([_source_row(s) for s in ss])

            elif args.cmd == "cite":
                commons.cite(args.belief_id, args.chunk_id, args.strength)
                _emit({"ok": True, "belief_id": args.belief_id,
                       "chunk_id": args.chunk_id})

            elif args.cmd == "why":
                prov = commons.why(args.belief_id)
                _emit(_prov(prov) if prov else {"error": "belief not found"})

            elif args.cmd == "challenges":
                cols, judged = commons.challenges(args.belief_id)
                _emit({"collisions": [{"other_agent": c.other_agent,
                                       "other_id": c.other_id,
                                       "other_claim": c.other_claim,
                                       "cosine": round(c.cosine, 3)} for c in cols],
                       "refutations": [{"by_agent": d.by_agent,
                                        "counter_id": d.from_id,
                                        "claim": d.from_claim} for d in judged]})

            elif args.cmd == "disagreements":
                ds = commons.disagreements()
                _emit([{"by_agent": d.by_agent, "refutes_agent": d.to_agent,
                        "counter_id": d.from_id, "counter_claim": d.from_claim,
                        "target_id": d.to_id, "target_claim": d.to_claim}
                       for d in ds])

            elif args.cmd == "temperature":
                _emit(commons.temperature(args.context))

            elif args.cmd == "report":
                md = commons.report(args.belief_id, title=args.title)
                if not md:
                    _emit({"error": "belief not found"})
                else:
                    if args.out:
                        with open(args.out, "w", encoding="utf-8") as fh:
                            fh.write(md)
                    _emit({"markdown": md, "written_to": args.out})

            elif args.cmd == "tend":
                g = Gardener(commons)
                r = g.survey()
                _emit({"report_markdown": g.render(r),
                       "needs_attention": r.needs_attention,
                       "open_contradictions": len(r.open_conflicts),
                       "stale_evidence": len(r.stale_cited),
                       "unsupported": len(r.unsupported),
                       "duplicates": len(r.exact_duplicates),
                       "load_bearing": len(r.load_bearing),
                       "chain_valid": r.chain_valid})

            elif args.cmd == "retire":
                _emit(Gardener(commons).retire(args.belief_id, args.reason))

            elif args.cmd == "resolve":
                _emit(Gardener(commons).resolve(args.keep_id, args.retire_id,
                                                args.reason))

            elif args.cmd == "verify":
                ok, failing = commons.verify()
                _emit({"chain_valid": ok, "failing_frames": failing})

            elif args.cmd == "transcript":
                _emit(commons.transcript())
        finally:
            commons.close()


if __name__ == "__main__":
    main()
