"""Reference Pareto front construction for HV/IGD/IGD+ computation.

Every problem's reference PF is generated ONCE (see Ref-gen-PF-all/generate_reference_pf.py)
and stored as a flat file in mcmop/reference_pf_files/<PROBLEM>.refpf; at runtime,
load_reference_pf() just reads it back -- no recomputation, so every run/analysis
sees the exact same, versioned reference set.

Generation procedure: pool each concept's densely-resampled analytical PF (>=300
points per concept, see mcmop.problems.dense_pareto_front), non-dominated sort the
union, normalize by that pooled front's own ideal/nadir, then greedy farthest-point
subset-select down to a fixed 101 points (seeded with the per-objective extremes so
the true boundary is never lost to a bad random draw) -- giving every problem in the
suite the same-sized reference set for fair cross-problem comparison. If a problem's
true pooled front has fewer than 101 points to begin with (a genuine property of that
problem, not a sampling shortfall -- e.g. MCMOP_I4's dominant concept UF5 has an
analytically fixed 21-point discrete Pareto front), all of it is kept as-is.
"""
import os

import numpy as np
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mcmop.problems import Concept

REFERENCE_PF_DIR = os.path.join(os.path.dirname(__file__), "reference_pf_files")

DENSE_N_POINTS = 300   # per-concept raw sampling density before pooling
N_SELECT = 101         # target reference-PF size after selection


def combined_nd_front(concepts: list[Concept], n_points: int = None) -> np.ndarray:
    """Pool each concept's known PF (scaled/shifted) and return the combined ND set.
    n_points=None uses each concept's default (~100-pt) analytical resolution;
    otherwise requests a denser front per concept (see dense_pareto_front)."""
    all_pf = np.vstack([c.scaled_pareto_front(n_points=n_points) for c in concepts])
    nds = NonDominatedSorting()
    front_idx = nds.do(all_pf, only_non_dominated_front=True)
    return all_pf[front_idx]


def _greedy_farthest_point_subset(points: np.ndarray, n_select: int) -> np.ndarray:
    """Greedy farthest-point sampling for an evenly spread subset of `points`,
    seeded with the per-objective extremes (argmin of each objective) so the
    true boundary of the front is always retained. Deterministic -- no RNG."""
    n = len(points)
    if n <= n_select:
        return np.arange(n)
    n_obj = points.shape[1]
    selected = sorted(set(int(np.argmin(points[:, j])) for j in range(n_obj)))
    min_dist = np.full(n, np.inf)
    for s in selected:
        d = np.linalg.norm(points - points[s], axis=1)
        min_dist = np.minimum(min_dist, d)
    min_dist[selected] = -1
    while len(selected) < n_select:
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
        d = np.linalg.norm(points - points[next_idx], axis=1)
        min_dist = np.minimum(min_dist, d)
        min_dist[next_idx] = -1
    return np.array(selected)


def build_reference_pf(concepts: list[Concept], dense_n_points: int = DENSE_N_POINTS,
                        n_select: int = N_SELECT) -> np.ndarray:
    """Builds a fresh reference PF from scratch: dense per-concept pooling,
    ideal/nadir normalization, extremes-seeded farthest-point selection. Used
    only by the one-time generation script -- runtime code should call
    load_reference_pf() instead, which just reads the stored result."""
    combined = combined_nd_front(concepts, n_points=dense_n_points)
    ideal, nadir = combined.min(axis=0), combined.max(axis=0)
    span = nadir - ideal
    span[span == 0] = 1.0
    normalized = (combined - ideal) / span
    sel_idx = _greedy_farthest_point_subset(normalized, n_select)
    return combined[sel_idx]


def save_reference_pf(problem: str, pf: np.ndarray) -> None:
    os.makedirs(REFERENCE_PF_DIR, exist_ok=True)
    np.savetxt(os.path.join(REFERENCE_PF_DIR, f"{problem}.refpf"), pf, delimiter=",")


def load_reference_pf(problem: str) -> np.ndarray:
    path = os.path.join(REFERENCE_PF_DIR, f"{problem}.refpf")
    pf = np.loadtxt(path, delimiter=",")
    if pf.ndim == 1:
        pf = pf.reshape(1, -1)
    return pf


def ideal_nadir(reference_pf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return reference_pf.min(axis=0), reference_pf.max(axis=0)
