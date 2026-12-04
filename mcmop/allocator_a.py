"""Algorithm A's allocator: population-size weights proposed by a local LLM (Ollama).

Everything else in the cycle loop (floor, total-budget conservation, resize
mechanics) is identical to Algorithm B -- see mco_framework.run_mco. This module
only builds the state summary sent to the LLM and turns its response into a
weight vector, falling back to Algorithm B's r_i rule on any failure.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from mcmop.mco_framework import Archive, AllocatorFn, ConceptState
from mcmop.ollama_client import call_ollama_allocator


def _ideal_distance(concept_min, pooled_ideal, pooled_nadir) -> float:
    """Normalized distance from a concept's best-so-far point to that cycle's pooled
    ideal, in [0, ~1] units of the pooled objective range at the time. Used to track
    whether a concept is still closing the gap, independent of its current r_i share."""
    concept_min = np.asarray(concept_min)
    pooled_ideal = np.asarray(pooled_ideal)
    span = np.asarray(pooled_nadir) - pooled_ideal
    span = np.where(span == 0, 1.0, span)
    return float(np.linalg.norm((concept_min - pooled_ideal) / span))


def _build_state_summary(cycle_idx: int, states: list[ConceptState], r_i: np.ndarray,
                          history: list[dict], archive: Archive, nfe_max: int,
                          max_history: int) -> dict:
    recent = history[-max_history:] if history else []
    all_F = np.vstack([s.F for s in states])
    pooled_ideal = all_F.min(axis=0)
    pooled_nadir = all_F.max(axis=0)

    concept_entries = []
    for i, s in enumerate(states):
        r_hist = [h["r_i"][i] for h in recent]
        pop_hist = [h["pop_sizes"][i] for h in recent]
        dist_hist = [
            _ideal_distance(h["concept_F_ranges"][i]["min"], h["pooled_ideal"], h["pooled_nadir"])
            for h in recent
        ]
        concept_entries.append({
            "name": s.concept.name,
            "n_vars": s.n_i,
            "min_allowed_pop": 2 * s.n_i,
            "pop_size": s.pop_size,
            "pop_size_history": pop_hist,
            "r_i_history": [round(float(x), 4) for x in r_hist],
            "current_r_i": round(float(r_i[i]), 4),
            "ideal_distance_history": [round(d, 4) for d in dist_hist],
            "F_range_min": np.round(s.F.min(axis=0), 4).tolist(),
            "F_range_max": np.round(s.F.max(axis=0), 4).tolist(),
        })

    return {
        "cycle": cycle_idx,
        "nfe_used": archive.n_eval_total,
        "nfe_max": nfe_max,
        "nfe_fraction_used": round(archive.n_eval_total / nfe_max, 4),
        "pooled_ideal_estimate": np.round(pooled_ideal, 4).tolist(),
        "pooled_nadir_estimate": np.round(pooled_nadir, 4).tolist(),
        "concepts": concept_entries,
    }


def make_llm_allocator(nfe_max: int, model: str = "qwen2.5:14b", max_history: int = 5,
                        temperature: float = 0.2, base_seed: int = 0, timeout: float = 180.0,
                        log_fn: Optional[Callable[[dict], None]] = None) -> AllocatorFn:
    """Returns an AllocatorFn closure bound to this run's nfe_max/model/seed."""

    def allocator_a(cycle_idx: int, states: list[ConceptState], r_i: np.ndarray,
                     history: list[dict], archive: Archive) -> np.ndarray:
        n_concepts = len(states)
        summary = _build_state_summary(cycle_idx, states, r_i, history, archive,
                                        nfe_max, max_history)
        seed = base_seed * 100_000 + cycle_idx
        resp = call_ollama_allocator(summary, n_concepts=n_concepts, model=model,
                                      temperature=temperature, seed=seed, timeout=timeout)

        record = {
            "cycle": cycle_idx,
            "success": resp.success,
            "weights": None if resp.weights is None else resp.weights.tolist(),
            "rationale": resp.rationale,
            "error": resp.error,
            "fallback_r_i": r_i.tolist() if not resp.success else None,
        }
        if log_fn is not None:
            log_fn(record)

        if resp.success:
            return resp.weights
        return r_i  # fallback: behave like Algorithm B for this cycle

    return allocator_a
