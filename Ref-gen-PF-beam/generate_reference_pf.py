"""Generate reference Pareto fronts for the 5 MCWB (multi-concept welded beam)
concepts, against the finalized concept definitions in mcmop/mcwb_concepts.py.

Process (per concept):
    - pop_size = 10 * n_var, 1000 generations, real constraints (native NSGA-II
      constrained survival -- feasibility-first, via pymoo's own machinery).
    - 11 independent runs (different seeds).
    - Each run's own feasibility-first ND front is extracted.
    - All 11 runs' ND fronts are pooled and re-filtered with one more
      feasibility-first ND-sort -> that concept's reference front.

Output: mcmop/pf_files/MCWB_<Concept>.pf (`x1,...,xn:f1,f2` per line, via
mcmop.mcwb_pf_tools.save_pf) -- the format mcmop.mcwb_concepts.MCWB_Base loads
at runtime (via MOMCProblem / the Concept wrapper in mcmop.problems). A copy
plus generation_summary.json is kept here as the source-of-record for how
these were built.

Usage:
    python Ref-gen-PF-beam/generate_reference_pf.py
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mcmop.mcwb_concepts import (MCWB_EquilateralTBeam, MCWB_HollowRectangular,
                                  MCWB_SolidRectangular, MCWB_SquareChannel,
                                  MCWB_TaperedChannel)
from mcmop.mcwb_pf_tools import save_pf

N_RUNS = 11
N_GEN = 1000
POP_MULTIPLIER = 10
SEED_BASE = 1000  # arbitrary, distinct from the main experiment's seed space (1-31)

CONCEPT_CLASSES = {
    "SolidRectangular": MCWB_SolidRectangular,
    "HollowRectangular": MCWB_HollowRectangular,
    "EquilateralTBeam": MCWB_EquilateralTBeam,
    "SquareChannel": MCWB_SquareChannel,
    "TaperedChannel": MCWB_TaperedChannel,
}

OUT_DIR = os.path.join(os.path.dirname(__file__), "pf_files")
MCMOP_PF_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mcmop", "pf_files"))


def feasible_first_nd(F: np.ndarray, CV: np.ndarray) -> np.ndarray:
    """Feasibility-first non-dominated front indices -- same convention used
    throughout mcmop.mco_framework / mcmop.metrics: if any feasible point
    exists, only feasible points can be in the front; otherwise, front is
    computed among the least-CV-violating points."""
    nds = NonDominatedSorting()
    feasible_idx = np.where(CV <= 0)[0]
    if len(feasible_idx) > 0:
        idx = feasible_idx[nds.do(F[feasible_idx], only_non_dominated_front=True)]
    else:
        candidates = np.where(CV == CV.min())[0]
        idx = candidates[nds.do(F[candidates], only_non_dominated_front=True)]
    return idx


def _one_run(concept_name: str, seed: int):
    cls = CONCEPT_CLASSES[concept_name]
    problem = cls(dummy_constraints=False)
    pop_size = POP_MULTIPLIER * problem.n_var
    algorithm = NSGA2(pop_size=pop_size)
    res = minimize(problem, algorithm, ("n_gen", N_GEN), seed=seed, verbose=False)

    F = res.pop.get("F")
    CV = res.pop.get("CV").flatten()
    X = res.pop.get("X")

    nd_idx = feasible_first_nd(F, CV)
    return concept_name, F[nd_idx], X[nd_idx], CV[nd_idx]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MCMOP_PF_DIR, exist_ok=True)

    tasks = [(name, SEED_BASE + i) for name in CONCEPT_CLASSES for i in range(N_RUNS)]
    pooled = {name: {"F": [], "X": [], "CV": []} for name in CONCEPT_CLASSES}

    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        futures = {ex.submit(_one_run, name, seed): (name, seed) for name, seed in tasks}
        for fut in as_completed(futures):
            name, seed = futures[fut]
            concept_name, F, X, CV = fut.result()
            pooled[concept_name]["F"].append(F)
            pooled[concept_name]["X"].append(X)
            pooled[concept_name]["CV"].append(CV)
            done += 1
            print(f"[{done}/{len(tasks)}] {concept_name} seed={seed} -> {len(F)} ND points "
                  f"(elapsed {time.time()-t0:.0f}s)")

    summary = {"n_runs": N_RUNS, "n_gen": N_GEN, "pop_multiplier": POP_MULTIPLIER,
               "seed_base": SEED_BASE, "concepts": {}}

    for concept_name, cls in CONCEPT_CLASSES.items():
        problem = cls(dummy_constraints=False)
        F_pool = np.vstack(pooled[concept_name]["F"])
        X_pool = np.vstack(pooled[concept_name]["X"])
        CV_pool = np.concatenate(pooled[concept_name]["CV"])

        final_idx = feasible_first_nd(F_pool, CV_pool)
        F_final, X_final = F_pool[final_idx], X_pool[final_idx]

        fname = f"MCWB_{concept_name}.pf"
        save_pf(os.path.join(OUT_DIR, fname), F_final, X_final)
        save_pf(os.path.join(MCMOP_PF_DIR, fname), F_final, X_final)

        summary["concepts"][concept_name] = {
            "n_var": problem.n_var, "pop_size": POP_MULTIPLIER * problem.n_var,
            "n_runs": N_RUNS, "n_gen": N_GEN, "n_pooled_before_final_nd": len(F_pool),
            "n_reference_points": len(F_final),
            "f1_range": [float(F_final[:, 0].min()), float(F_final[:, 0].max())],
            "f2_range": [float(F_final[:, 1].min()), float(F_final[:, 1].max())],
        }
        print(f"{concept_name}: {len(F_pool)} pooled -> {len(F_final)} reference points")

    with open(os.path.join(OUT_DIR, "generation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nDone in {time.time()-t0:.0f}s. Reference PFs written to {OUT_DIR}/ and {MCMOP_PF_DIR}/")


if __name__ == "__main__":
    main()
