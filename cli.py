"""Agora CLI — lets independent agent processes drive one shared commons.

Every write serializes through a cross-process lock file (the engine opens
the .sfg without an exclusive lock, so concurrent writers must coordinate
here). Each invocation opens the store, does one op, closes. JSON on stdout
so an agent can parse it.

Usage:
  python cli.py consult      --store P "<context>"
  python cli.py assert        --store P --agent A "<claim>" [--derived-from id,id] [--refutes id]
  python cli.py challenges     --store P <belief_id>
  python cli.py disagreements  --store P
  python cli.py transcript     --store P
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
from agora import Agora  # noqa: E402


class FileLock:
    """Minimal cross-process spinlock via O_CREAT|O_EXCL lock file."""

    def __init__(self, path: str, timeout: float = 120.0):
        self.lockpath = path + ".lock"
        self.timeout = timeout
        self.fd = None

    def __enter__(self):
        start = time.time()
        while True:
            try:
                self.fd = os.open(self.lockpath, os.O_CREAT | os.O_EXCL | os.O_RDWR)
                os.write(self.fd, str(os.getpid()).encode())
                return self
            except FileExistsError:
                if time.time() - start > self.timeout:
                    # Stale lock breaker: assume a crashed holder after timeout.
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


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_store(p):
        p.add_argument("--store", required=True)

    p = sub.add_parser("consult"); add_store(p)
    p.add_argument("context"); p.add_argument("--k", type=int, default=8)
    p.add_argument("--tau", type=float, default=0.45)

    p = sub.add_parser("assert"); add_store(p)
    p.add_argument("--agent", required=True); p.add_argument("claim")
    p.add_argument("--derived-from", default=""); p.add_argument("--refutes", default="")
    p.add_argument("--confidence", type=float, default=1.0)

    p = sub.add_parser("challenges"); add_store(p); p.add_argument("belief_id")
    p = sub.add_parser("disagreements"); add_store(p)
    p = sub.add_parser("transcript"); add_store(p)

    args = ap.parse_args()

    # Reads don't mutate, but opening still replays; lock everything for
    # simplicity and safety on a small store.
    with FileLock(args.store):
        commons = Agora(args.store)
        try:
            if args.cmd == "consult":
                bs = commons.consult(args.context, k=args.k, tau=args.tau)
                _emit([{"id": b.id, "agent": b.agent, "claim": b.claim,
                        "score": round(b.score, 3)} for b in bs])

            elif args.cmd == "assert":
                dfrom = [x for x in args.derived_from.split(",") if x]
                refs = [x for x in args.refutes.split(",") if x]
                bid, cols = commons.assert_belief(
                    args.agent, args.claim, derived_from=dfrom,
                    refutes=refs, confidence=args.confidence)
                _emit({"belief_id": bid,
                       "collisions": [{"other_agent": c.other_agent,
                                       "other_id": c.other_id,
                                       "other_claim": c.other_claim,
                                       "cosine": round(c.cosine, 3)} for c in cols]})

            elif args.cmd == "challenges":
                cols, judged = commons.challenges(args.belief_id)
                _emit({"collisions": [{"other_agent": c.other_agent,
                                       "other_claim": c.other_claim,
                                       "cosine": round(c.cosine, 3)} for c in cols],
                       "refutations": [{"by_agent": d.by_agent,
                                        "claim": d.from_claim} for d in judged]})

            elif args.cmd == "disagreements":
                ds = commons.disagreements()
                _emit([{"by_agent": d.by_agent, "refutes_agent": d.to_agent,
                        "counter_claim": d.from_claim, "target_claim": d.to_claim}
                       for d in ds])

            elif args.cmd == "transcript":
                _emit(commons.transcript())
        finally:
            commons.close()


if __name__ == "__main__":
    main()
