"""Agora — research reinforcement memory over SERAPH.

A shared belief memory where every note carries its author, conflicting notes
are flagged, conclusions trace to their sources, and the whole record is
tamper-evident. See README.md.
"""
from .core import (
    Agora, AgoraOps, Agent, Belief, Source, SourceDoc,
    Collision, Disagreement, Provenance, Route,
    REL_DERIVED_FROM, REL_SUPPORTS, REL_REFUTES, REL_CITES,
    RETRIEVE_TAU, REFERENCE_TAU, RECALIBRATE_EVERY, store_tau, live_search,
    to_time, live_at,
)
from .gardener import Gardener, GardenReport

__all__ = [
    "RETRIEVE_TAU", "REFERENCE_TAU", "RECALIBRATE_EVERY", "store_tau", "live_search",
    "to_time", "live_at",
    "Agora", "AgoraOps", "Agent", "Belief", "Source", "SourceDoc",
    "Collision", "Disagreement", "Provenance", "Route",
    "REL_DERIVED_FROM", "REL_SUPPORTS", "REL_REFUTES", "REL_CITES",
    "Gardener", "GardenReport",
]
