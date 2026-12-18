"""Time on the record — what was believed then, what changed since, when it happened.
Deterministic.

A commons is asked "who concluded what, when, and on what basis". The store
keeps two times for every belief: when it was WRITTEN, which the store sets and
nobody can choose, and when its content HAPPENED, which the author may state.
The reads take both.

Proves:
  1. `consult(as_of=T)` reads the commons as it stood at T: a belief written
     later is not there, and a belief retired later IS there, marked as retired
     since — the question "what did we believe when we decided?" has an answer;
  2. `consult(since=T)` returns only what was written from T on — catching up;
  3. a belief may state when its content happened (`occurred_at`); the written
     time stays the store's own, and a window on event time finds the belief by
     when it happened however late it was recorded;
  4. evidence carries event time the same way, and `evidence_for(as_of=T)`
     does not return a document ingested after T;
  5. a time without a timezone is refused;
  6. the chain verifies.
"""
import datetime as dt
import os
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root
from agora import Agora, Gardener, to_time  # noqa: E402

STORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "time_test.sfg")
UTC = dt.timezone.utc


def hr(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


def now():
    """A moment strictly between two writes."""
    time.sleep(0.03)
    t = dt.datetime.now(UTC)
    time.sleep(0.03)
    return t


def claims(beliefs):
    return [b.claim[:44] for b in beliefs]


def main():
    c = Agora(STORE, reset=True)
    Q = "What dose of the compound is effective?"

    hr("1 — as_of: the commons as it stood")
    old, _ = c.assert_belief("lab-a", "The effective dose of the compound is 40 milligrams.")
    t1 = now()
    new, _ = c.assert_belief("lab-b", "A repeat trial puts the effective dose at 25 milligrams.",
                             refutes=[old])
    t2 = now()
    Gardener(c).retire(old, reason="superseded by the repeat trial")
    t3 = now()

    today = c.consult(Q, tau=0.3)
    at_t1 = c.consult(Q, tau=0.3, as_of=t1)
    at_t2 = c.consult(Q, tau=0.3, as_of=t2)
    at_t3 = c.consult(Q, tau=0.3, as_of=t3)
    print(f"  today        : {claims(today)}")
    print(f"  as of t1     : {claims(at_t1)}")
    print(f"  as of t2     : {[(b.claim[:30], 'retired since' if b.superseded else 'still live') for b in at_t2]}")
    print(f"  as of t3     : {claims(at_t3)}")
    assert [b.id for b in today] == [new], "today only the repeat trial is live"
    assert [b.id for b in at_t1] == [old], "at t1 only the first belief existed"
    assert {b.id for b in at_t2} == {old, new}, "at t2 both were live"
    assert next(b for b in at_t2 if b.id == old).superseded, "and the read says which was retired since"
    assert [b.id for b in at_t3] == [new], "at t3 the first had been retired"

    hr("2 — since: catching up")
    fresh = c.consult(Q, tau=0.3, since=t1)
    print(f"  written since t1: {claims(fresh)}")
    assert [b.id for b in fresh] == [new]
    assert c.consult(Q, tau=0.3, since=t3) == [], "nothing was written after t3"

    hr("3 — when it happened is not when it was written")
    observed = dt.datetime(2026, 3, 14, 9, 30, tzinfo=UTC)
    late, _ = c.assert_belief(
        "lab-a", "The first batch of the compound degraded within a week at room temperature.",
        occurred_at=observed)
    b = c._belief(late)
    written = dt.datetime.fromtimestamp(b.timestamp / 1e6, UTC)
    print(f"  happened : {dt.datetime.fromtimestamp(b.occurred_at / 1e6, UTC):%Y-%m-%d %H:%M} (stated by the author)")
    print(f"  written  : {written:%Y-%m-%d %H:%M} (set by the store)")
    assert b.occurred_at == to_time(observed) and b.timestamp > b.occurred_at
    spring = (dt.datetime(2026, 3, 1, tzinfo=UTC), dt.datetime(2026, 4, 1, tzinfo=UTC))
    in_spring = c.consult("How stable is the compound in storage?", tau=0.3, occurred=spring)
    print(f"  beliefs about what happened in March: {claims(in_spring)}")
    assert [x.id for x in in_spring] == [late], "found by when it happened, not when it was recorded"
    assert c.consult("How stable is the compound in storage?", tau=0.3,
                     occurred=("2026-05-01T00:00:00Z", "2026-06-01T00:00:00Z")) == []

    hr("4 — evidence carries time too")
    t4 = now()
    doc = c.ingest_source("# Stability report\n\nThe compound loses half its potency after six days "
                          "at room temperature and is stable for a year when frozen.",
                          title="stability report", occurred_at="2026-03-20T00:00:00Z")
    found = c.evidence_for("How long does the compound stay potent?", tau=0.3)
    before = c.evidence_for("How long does the compound stay potent?", tau=0.3, as_of=t4)
    print(f"  evidence now: {len(found)} passage(s); as of before the ingest: {len(before)}")
    assert found and found[0].id in doc.chunk_ids and before == []

    hr("5 — a time must say where it is")
    try:
        c.consult(Q, as_of=dt.datetime(2026, 3, 14, 9, 30))
        raise AssertionError("a naive datetime must be refused")
    except ValueError as e:
        print(f"  refused: {e}")

    ok, failing = c.verify()
    print(f"\n  verify(): chain_valid={ok}  failing={failing}")
    assert ok and not failing
    c.close()
    print("\n✅ time green — the commons answers what was believed at a moment (including what "
          "has been retired since), what changed since, and what happened when; the chain verifies.")


if __name__ == "__main__":
    main()
