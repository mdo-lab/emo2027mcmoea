"""Shared cycle-based Multi-Concept Optimization (MCO) framework.

Implements the common backbone described in the plan:

    Initialize P_i ~ LHS(N_i_init) per concept, evaluate, archive.
    for cycle in 1..Q:
        run pymoo NSGA-II per concept for M generations (independent)
        pool final populations -> ND-sort -> r_i (contribution fraction)
        weight_i = r_i                     [Algorithm B]
        weight_i = allocator_fn(...)        [Algorithm A supplies this instead]
        N_i_next = apportion(weight_i, floor=2*n_i, target_total=sum(N_i_init))
        resize each concept's population to N_i_next (shrink via ND+crowding,
        grow via mating-generated offspring)
    Output pooled ND set + full archive.

Algorithm A and B differ ONLY in the `allocator_fn` passed to `run_mco`; every
other mechanic (apportionment, resize, NFE bookkeeping) is identical code.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.evaluator import Evaluator
from pymoo.core.mating import Mating
from pymoo.core.population import Population
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.lhs import LHS
from pymoo.operators.selection.rnd import RandomSelection
from pymoo.operators.survival.rank_and_crowding import RankAndCrowding
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mcmop.problems import Concept

CHECKPOINT_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)


@dataclass
class ConceptState:
    concept: Concept
    problem: "ScaledConceptProblem"
    X: np.ndarray
    F: np.ndarray
    CV: np.ndarray  # constraint violation per individual (0 = feasible; all-zero for unconstrained concepts)
    n_i: int = field(init=False)

    def __post_init__(self):
        self.n_i = self.concept.n_var

    @property
    def pop_size(self) -> int:
        return len(self.X)


@dataclass
class Archive:
    """Records every evaluated solution across all concepts, for the whole run."""
    X: dict = field(default_factory=dict)   # concept_name -> list[np.ndarray]
    F: dict = field(default_factory=dict)
    n_eval_total: int = 0

    def add(self, concept_name: str, X: np.ndarray, F: np.ndarray, n_eval: int = None):
        """`n_eval` is the TRUE number of new evaluations performed (may exceed
        len(X) when X/F only holds the surviving population after several
        generations of internal offspring evaluation/selection); defaults to
        len(X) for call sites where every row in X is itself a fresh evaluation
        (e.g. initialization, or a grow-fill offspring batch)."""
        self.X.setdefault(concept_name, []).append(X)
        self.F.setdefault(concept_name, []).append(F)
        self.n_eval_total += n_eval if n_eval is not None else len(X)


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------

def initialize_all(concepts: list[Concept], K: int, seed: int) -> tuple[list[ConceptState], Archive]:
    archive = Archive()
    states = []
    rng = np.random.default_rng(seed)
    for idx, concept in enumerate(concepts):
        n_init = K * concept.n_var
        problem = concept.as_pymoo_problem()
        sub_seed = int(rng.integers(0, 2**31 - 1))
        sampling = LHS()
        X = sampling(problem, n_init, random_state=np.random.RandomState(sub_seed)).get("X")
        X = np.round(X, 4)
        F, CV = concept.evaluate_cv(X)
        states.append(ConceptState(concept=concept, problem=problem, X=X, F=F, CV=CV))
        archive.add(concept.name, X, F)
    return states, archive


# ---------------------------------------------------------------------------
# Per-cycle NSGA-II evolution
# ---------------------------------------------------------------------------

def run_generations(state: ConceptState, n_gen: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Warm-start NSGA-II from state.X/F for exactly `n_gen` generations of NEW
    offspring (verified empirically: passing a Population with F set via
    `.set("F", ...)` makes pymoo's ('n_gen', k) termination produce exactly k
    offspring rounds of len(pop) evaluations each -- no re-evaluation of the
    warm-start population, no off-by-one discount). For constrained concepts
    (state.problem.n_constr > 0), pymoo's own evaluator recomputes G/CV for
    every infill generation automatically (confirmed empirically: the G we
    don't pre-set on the warm-start pop gets filled in during the first infill
    eval, without an extra NFE cost), so NSGA2's default feasibility-first
    survival applies with no extra plumbing here."""
    pop = Population.new("X", state.X)
    pop.set("F", state.F)
    algo = NSGA2(pop_size=len(state.X), sampling=pop)
    res = minimize(state.problem, algo, ("n_gen", n_gen), seed=seed, verbose=False)
    final_pop = res.algorithm.pop
    X_new = final_pop.get("X")
    F_new = final_pop.get("F")
    CV_new = final_pop.get("CV").ravel()
    n_eval = res.algorithm.evaluator.n_eval
    return X_new, F_new, CV_new, n_eval


# ---------------------------------------------------------------------------
# ND-contribution fractions (r_i) -- Algorithm B's allocation signal
# ---------------------------------------------------------------------------

def nd_contribution_fractions(states: list[ConceptState]) -> np.ndarray:
    all_F = np.vstack([s.F for s in states])
    all_CV = np.concatenate([s.CV for s in states])
    labels = np.concatenate([[i] * len(s.F) for i, s in enumerate(states)])
    nds = NonDominatedSorting()

    # feasibility-first ND front (matches pymoo's own constrained-domination
    # convention): if any feasible point exists, only feasible points can be in
    # the front; if none exist, front is computed among the least-CV-violating
    # points. All-zero CV (every unconstrained problem) reduces to the plain
    # F-only ND sort this replaced.
    feasible_idx = np.where(all_CV <= 0)[0]
    if len(feasible_idx) > 0:
        nd_local = nds.do(all_F[feasible_idx], only_non_dominated_front=True)
        nd_idx = feasible_idx[nd_local]
    else:
        candidates = np.where(all_CV == all_CV.min())[0]
        nd_local = nds.do(all_F[candidates], only_non_dominated_front=True)
        nd_idx = candidates[nd_local]
    nd_labels = labels[nd_idx]
    counts = np.array([(nd_labels == i).sum() for i in range(len(states))], dtype=float)
    total = counts.sum()
    if total == 0:
        return np.ones(len(states)) / len(states)
    return counts / total


# ---------------------------------------------------------------------------
# Apportionment: floor + largest-remainder proportional distribution
# ---------------------------------------------------------------------------

def apportion(weights: np.ndarray, floors: np.ndarray, target_total: int) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    floors = np.asarray(floors, dtype=int)
    if weights.sum() <= 0 or np.any(~np.isfinite(weights)):
        weights = np.ones_like(weights)
    weights = weights / weights.sum()

    floor_sum = int(floors.sum())
    remaining = target_total - floor_sum
    if remaining <= 0:
        # degenerate: floors alone already meet/exceed target; just use floors
        return floors.copy()

    raw = floors + remaining * weights
    base = np.floor(raw).astype(int)
    leftover = target_total - int(base.sum())
    remainders = raw - base
    # distribute leftover units to the largest fractional remainders
    order = np.argsort(-remainders)
    for k in range(leftover):
        base[order[k % len(base)]] += 1
    return base


# ---------------------------------------------------------------------------
# Resize: shrink via ND+crowding survival, grow via mating-generated offspring
# ---------------------------------------------------------------------------

def resize_population(state: ConceptState, new_size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    pop = Population.new("X", state.X)
    pop.set("F", state.F)
    # feed CV in directly (cached on the Individual) so RankAndCrowding's default
    # feasibility-first split -- pymoo.core.survival.Survival.do -- works without
    # needing to recompute constraints from scratch; no-op for unconstrained
    # concepts since problem.has_constraints() is False and this split is skipped.
    pop.set("CV", state.CV.reshape(-1, 1))

    if new_size <= len(pop):
        survivors = RankAndCrowding().do(state.problem, pop, n_survive=new_size)
        return survivors.get("X"), survivors.get("F"), survivors.get("CV").ravel(), 0

    n_extra = new_size - len(pop)
    mating = Mating(selection=RandomSelection(), crossover=SBX(prob=0.9, eta=15),
                     mutation=PM(eta=20))
    rs = np.random.RandomState(seed)
    offspring = mating.do(state.problem, pop, n_extra, random_state=rs)
    X_off = np.round(offspring.get("X"), 4)
    F_off, CV_off = state.concept.evaluate_cv(X_off)
    X_grown = np.vstack([state.X, X_off])
    F_grown = np.vstack([state.F, F_off])
    CV_grown = np.concatenate([state.CV, CV_off])
    return X_grown, F_grown, CV_grown, n_extra


# ---------------------------------------------------------------------------
# Main cycle loop
# ---------------------------------------------------------------------------

AllocatorFn = Callable[[int, list[ConceptState], np.ndarray, list[dict], Archive], np.ndarray]


def allocator_b(cycle_idx: int, states: list[ConceptState], r_i: np.ndarray, history: list[dict],
                 archive: Archive) -> np.ndarray:
    """Algorithm B: allocation weight IS the ND-contribution fraction."""
    return r_i


@dataclass
class RunResult:
    history: list[dict]
    archive: Archive
    final_states: list[ConceptState]
    checkpoints: dict  # fraction -> {"F_pooled": ..., "CV_pooled": ..., "nfe": ...}


def run_mco(concepts: list[Concept], nfe_max: int, M: int, K: int, seed: int,
            allocator_fn: AllocatorFn = allocator_b,
            checkpoint_fractions=CHECKPOINT_FRACTIONS) -> RunResult:
    rng = np.random.default_rng(seed)
    states, archive = initialize_all(concepts, K=K, seed=seed)
    target_total = sum(s.pop_size for s in states)
    floors = np.array([2 * s.n_i for s in states])

    history: list[dict] = []
    checkpoints = {}
    remaining_fracs = list(checkpoint_fractions)

    cycle_idx = 0
    while archive.n_eval_total < nfe_max:
        cycle_idx += 1
        cycle_seed_base = seed * 100_000 + cycle_idx * 1000

        # 1) evolve each concept independently for M generations
        for i, s in enumerate(states):
            X_new, F_new, CV_new, n_eval = run_generations(s, M, seed=cycle_seed_base + i)
            s.X, s.F, s.CV = X_new, F_new, CV_new
            archive.add(s.concept.name, X_new, F_new, n_eval=n_eval)

        # 2) pooled ND-sort -> r_i
        r_i = nd_contribution_fractions(states)

        # 3) allocation weights (identity for B, LLM-provided for A)
        weights = allocator_fn(cycle_idx, states, r_i, history, archive)

        # 4) apportion next cycle's population sizes
        n_next = apportion(weights, floors, target_total)

        # 5) resize
        for i, s in enumerate(states):
            X_r, F_r, CV_r, n_extra_eval = resize_population(s, int(n_next[i]), seed=cycle_seed_base + 500 + i)
            s.X, s.F, s.CV = X_r, F_r, CV_r
            if n_extra_eval > 0:
                archive.add(s.concept.name, X_r[-n_extra_eval:], F_r[-n_extra_eval:])

        # 6) log history entry (used both for checkpointing and as LLM context)
        pooled_F_post_resize = np.vstack([s.F for s in states])
        history.append({
            "cycle": cycle_idx,
            "nfe": archive.n_eval_total,
            "pop_sizes": [s.pop_size for s in states],
            "r_i": r_i.tolist(),
            "weights": np.asarray(weights).tolist(),
            "concept_F_ranges": [
                {"min": s.F.min(axis=0).tolist(), "max": s.F.max(axis=0).tolist()}
                for s in states
            ],
            "pooled_ideal": pooled_F_post_resize.min(axis=0).tolist(),
            "pooled_nadir": pooled_F_post_resize.max(axis=0).tolist(),
        })

        # 7) checkpoint metrics if we've crossed a fraction of nfe_max
        frac_progress = archive.n_eval_total / nfe_max
        while remaining_fracs and frac_progress >= remaining_fracs[0]:
            frac = remaining_fracs.pop(0)
            pooled_F = np.vstack([s.F for s in states])
            pooled_CV = np.concatenate([s.CV for s in states])
            checkpoints[frac] = {"F_pooled": pooled_F, "CV_pooled": pooled_CV,
                                  "nfe": archive.n_eval_total, "cycle": cycle_idx}

    # ensure the 1.0 checkpoint always exists even if nfe slightly overshoots
    if 1.0 not in checkpoints:
        pooled_F = np.vstack([s.F for s in states])
        pooled_CV = np.concatenate([s.CV for s in states])
        checkpoints[1.0] = {"F_pooled": pooled_F, "CV_pooled": pooled_CV,
                             "nfe": archive.n_eval_total, "cycle": cycle_idx}

    return RunResult(history=history, archive=archive, final_states=states, checkpoints=checkpoints)
