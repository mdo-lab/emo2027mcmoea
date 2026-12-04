"""Generate the 101-point reference PF for every problem in the suite (25 standard
bi-objective MCMOP problems + the MCWB beam problem), once, and store the result.

Procedure per problem (see mcmop.reference_pf.build_reference_pf):
    - Pool each concept's densely-resampled analytical PF (>=300 points/concept).
    - Non-dominated sort the pooled union.
    - Normalize by that pooled front's own ideal/nadir.
    - Greedy farthest-point subset-select down to 101 points, seeded with the
      per-objective extremes so the true boundary is always kept.
    - If the pooled front has fewer than 101 points to start with, keep all of it
      (a genuine property of that problem -- not a sampling shortfall).

Output: mcmop/reference_pf_files/<PROBLEM>.refpf (plain "f1,f2" per line) plus a
copy + generation_summary.json here, as the source-of-record for how these were
built.

Usage:
    python Ref-gen-PF-all/generate_reference_pf.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from experiments.config import PROBLEMS
from mcmop.problems import build_concepts
from mcmop.reference_pf import (DENSE_N_POINTS, N_SELECT, build_reference_pf,
                                 save_reference_pf)

OUT_DIR = os.path.join(os.path.dirname(__file__), "pf_files")

# Known, verified exceptions where the true combined Pareto front has fewer than
# N_SELECT points -- a genuine mathematical property of that problem, not a
# sampling shortfall. See mcmop/custom_problems.py UF5._calc_pareto_front and its
# docstring for the proof: UF5's shared "base" perturbation term is added
# identically to both objectives and is zero at exactly 21 x0 values (k/20, k=0..20),
# strictly dominating every other x0 -- so UF5, and therefore any MCMOP problem
# where UF5 is the sole non-dominated concept, cannot have more than 21 true
# Pareto-optimal reference points without deviating from the standard CEC'09 UF5
# benchmark definition.
KNOWN_SHORT_EXCEPTIONS = {
    "MCMOP_I4": "dominant concept is UF5, whose true Pareto front is a fixed "
                "21-point discrete set (CEC'09 benchmark property, not a sampling gap)",
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    summary = {"dense_n_points_per_concept": DENSE_N_POINTS, "n_select_target": N_SELECT,
               "known_short_exceptions": KNOWN_SHORT_EXCEPTIONS, "problems": {}}

    for problem in PROBLEMS:
        concepts = build_concepts(problem)
        ref_pf = build_reference_pf(concepts)
        save_reference_pf(problem, ref_pf)
        # keep a copy here too, as the source-of-record alongside the summary
        import numpy as np
        np.savetxt(os.path.join(OUT_DIR, f"{problem}.refpf"), ref_pf, delimiter=",")

        n_pts = len(ref_pf)
        note = KNOWN_SHORT_EXCEPTIONS.get(problem, "")
        flag = "" if n_pts == N_SELECT else f"  <-- SHORT ({n_pts} < {N_SELECT}): {note or 'UNEXPECTED, investigate'}"
        print(f"{problem:15s} n_concepts={len(concepts):d}  reference_pf={n_pts:4d}{flag}")

        summary["problems"][problem] = {
            "n_concepts": len(concepts),
            "n_reference_points": n_pts,
            "f1_range": [float(ref_pf[:, 0].min()), float(ref_pf[:, 0].max())],
            "f2_range": [float(ref_pf[:, 1].min()), float(ref_pf[:, 1].max())],
            "note": note,
        }

    with open(os.path.join(OUT_DIR, "generation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    short = {p: s["n_reference_points"] for p, s in summary["problems"].items()
             if s["n_reference_points"] < N_SELECT}
    print(f"\nDone. {len(PROBLEMS)} problems written to mcmop/reference_pf_files/ "
          f"(+ copy in {OUT_DIR}/).")
    if short:
        print(f"Problems short of {N_SELECT} points (genuine front size, not an error): {short}")


if __name__ == "__main__":
    main()
