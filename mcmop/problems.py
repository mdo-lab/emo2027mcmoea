"""MCMOP (Multi-Concept Multi-Objective Optimization) problem definitions.

Reconstructs all 25 bi-objective instances plus MCMOP_III10 (tri-objective) from
Niloy, Singh & Ray (2024), "A benchmark test suite for evolutionary multi-objective
multi-concept optimization" (Table 3/4/6). Concepts are built from pymoo's native
ZDT/DTLZ/WFG problem classes wherever possible; CDTLZ2, IDTLZ2, MaF1, MaF4, UF5,
UF6, UF7 (not shipped by pymoo) are implemented in custom_problems.py, translated
directly from PlatEMO's MATLAB reference source (the library the benchmark paper
itself used) and verified against the closed-form Pareto front.

Documented deviations from the paper (do not affect the A-vs-B comparison since
both algorithms see the identical modified instance): pymoo's WFG implementation
enforces a minimum position-parameter count k>=4 and, for WFG2/WFG3, an even
distance-parameter count l. This is incompatible with several of the paper's
low-dimensional WFG instances, which are bumped up to the smallest valid
dimensionality instead: WFG1/WFG4/WFG5/WFG6 to D=5 minimum (k=4, l=1), WFG3 to
D=6 minimum (k=4, l=2). Bumps are noted inline below wherever applied.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from pymoo.core.problem import Problem
from pymoo.problems.multi.zdt import ZDT1, ZDT2, ZDT3, ZDT4, ZDT6
from pymoo.problems.many.dtlz import DTLZ1, DTLZ2, DTLZ3, DTLZ4, DTLZ5, DTLZ6, DTLZ7
from pymoo.problems.many.wfg import WFG1, WFG3, WFG4, WFG5, WFG6

from mcmop.custom_problems import CDTLZ2, IDTLZ2, MaF1, MaF4, UF5, UF6, UF7


@dataclass
class Concept:
    """A single concept: its own variable space, objective/constraint functions."""
    name: str
    base_problem: Problem       # unscaled pymoo problem (its own xl/xu, n_var, n_obj)
    alpha: np.ndarray            # scaling factors, shape (n_obj,)
    beta: np.ndarray             # shifting factors, shape (n_obj,)

    @property
    def n_var(self) -> int:
        return self.base_problem.n_var

    @property
    def n_obj(self) -> int:
        return self.base_problem.n_obj

    @property
    def xl(self) -> np.ndarray:
        return self.base_problem.xl

    @property
    def xu(self) -> np.ndarray:
        return self.base_problem.xu

    @property
    def n_constr(self) -> int:
        return self.base_problem.n_constr

    def _raw_evaluate(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Single evaluation call -> (F, G), scaled/shifted F and raw constraint
        values (G has 0 columns for concepts with no constraints)."""
        out = {}
        self.base_problem._evaluate(X, out)
        F = out["F"] * self.alpha + self.beta
        G = out.get("G", np.zeros((X.shape[0], 0)))
        return F, G

    def evaluate(self, X: np.ndarray) -> np.ndarray:
        """Vectorized evaluation of raw variables X (n_pop, n_var) -> F (n_pop, n_obj)."""
        F, _ = self._raw_evaluate(X)
        return F

    def evaluate_cv(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized evaluation -> (F, CV). CV is the summed positive constraint
        violation per solution (0 everywhere for concepts with no constraints)."""
        F, G = self._raw_evaluate(X)
        CV = np.sum(np.maximum(G, 0.0), axis=1) if G.shape[1] > 0 else np.zeros(X.shape[0])
        return F, CV

    def scaled_pareto_front(self, n_points: int = None) -> np.ndarray:
        if n_points is None:
            pf = self.base_problem.pareto_front()
        else:
            pf = dense_pareto_front(self.base_problem, n_points)
        return pf * self.alpha + self.beta

    def as_pymoo_problem(self) -> "ScaledConceptProblem":
        return ScaledConceptProblem(self)


def dense_pareto_front(base_problem: Problem, target: int) -> np.ndarray:
    """Requests a denser analytical Pareto front than pymoo's ~100-point default.
    Tries every calling convention actually used across this suite's problem
    families (ZDT/DTLZ/WFG/custom) and keeps whichever result has the most points
    -- NOT just the first one that doesn't raise, since some classes (the WFG
    family) accept arbitrary **kwargs without error but silently ignore ones they
    don't recognize, defaulting to their own ~100-point resolution regardless of
    what's requested. Some fronts are genuinely incapable of more points no
    matter which convention is used -- e.g. UF5's true Pareto front is a fixed
    21-point discrete set, and every strategy below will agree on that -- in
    which case the natural/true count is returned as-is rather than fabricated."""
    from pymoo.util.ref_dirs import get_reference_directions

    candidates = []
    for kwargs in [
        dict(n_pareto_points=target),
        dict(n_points=target),
        dict(ref_dirs=get_reference_directions("das-dennis", base_problem.n_obj, n_partitions=target - 1)),
    ]:
        try:
            candidates.append(base_problem.pareto_front(use_cache=False, **kwargs))
        except TypeError:
            continue
    if not candidates:
        return base_problem.pareto_front(use_cache=False)
    return max(candidates, key=len)


class ScaledConceptProblem(Problem):
    """Wraps a Concept as a standalone vectorized pymoo Problem (for NSGA-II)."""

    def __init__(self, concept: Concept):
        self.concept = concept
        super().__init__(
            n_var=concept.n_var,
            n_obj=concept.n_obj,
            n_constr=concept.n_constr,
            xl=concept.xl,
            xu=concept.xu,
            vtype=float,
        )

    def _evaluate(self, X, out, *args, **kwargs):
        F, G = self.concept._raw_evaluate(X)
        out["F"] = F
        if self.concept.n_constr > 0:
            out["G"] = G


def _concept(name, cls, alpha, beta, **kwargs) -> Concept:
    base = cls(**kwargs)
    return Concept(name=name, base_problem=base, alpha=np.array(alpha, dtype=float),
                    beta=np.array(beta, dtype=float))


# ---------------------------------------------------------------------------
# The 5 chosen MCMOP instances (Table 3 of the benchmark paper).
# Each entry: list of Concept factories (built fresh per call, since pymoo
# Problem instances are not guaranteed side-effect-free to share across processes).
# ---------------------------------------------------------------------------

def _mcmop_i1():
    betas = [[0.3, 0], [0.9, -0.7], [-0.8, -0.8], [0.1, 0], [-0.9, -0.9]]
    return [
        _concept(f"C{i+1}_DTLZ2", DTLZ2, alpha=[1, 1], beta=betas[i], n_var=3, n_obj=2)
        for i in range(5)
    ]


def _mcmop_i2():
    return [
        _concept("C1_ZDT1", ZDT1, alpha=[1, 1], beta=[-0.5, -0.7], n_var=4),
        _concept("C2_ZDT4", ZDT4, alpha=[1, 1], beta=[0.9, -0.7], n_var=4),
        _concept("C3_CDTLZ2", CDTLZ2, alpha=[1, 1], beta=[-0.8, -0.8], n_var=3, n_obj=2),
        _concept("C4_IDTLZ2", IDTLZ2, alpha=[1, 1], beta=[0.1, 0], n_var=3, n_obj=2),
    ]


def _mcmop_i3():
    return [
        _concept("C1_WFG3", WFG3, alpha=[1, 1], beta=[0.9, 0.7], n_var=6, n_obj=2, k=4),  # D5->6 (l even)
        _concept("C2_DTLZ1", DTLZ1, alpha=[1, 1], beta=[-0.9, -0.9], n_var=4, n_obj=2),
        _concept("C3_UF5", UF5, alpha=[1, 1], beta=[0.8, -0.6], n_var=3),
        _concept("C4_UF6", UF6, alpha=[1, 1], beta=[0.8, 0.9], n_var=3),
    ]


def _mcmop_i4():
    return [
        _concept("C1_WFG3", WFG3, alpha=[1, 1], beta=[0.9, 0.7], n_var=6, n_obj=2, k=4),  # D5->6 (l even)
        _concept("C2_UF5", UF5, alpha=[1, 1], beta=[-0.9, -0.9], n_var=3),
        _concept("C3_UF6", UF6, alpha=[1, 1], beta=[0.8, -0.6], n_var=4),
        _concept("C4_DTLZ1", DTLZ1, alpha=[1, 1], beta=[0.8, 0.9], n_var=5, n_obj=2),
    ]


def _mcmop_i7():
    return [
        _concept("C1_DTLZ1", DTLZ1, alpha=[1.3, 13.5], beta=[62.2, -6.8], n_var=3, n_obj=2),
        _concept("C2_DTLZ2", DTLZ2, alpha=[75, 5.7], beta=[1.6, -5], n_var=4, n_obj=2),
        _concept("C3_DTLZ3", DTLZ3, alpha=[1, 4.8], beta=[6.3, -0.1], n_var=3, n_obj=2),
        _concept("C4_DTLZ5", DTLZ5, alpha=[67.2, 9.6], beta=[-58.3, -8.8], n_var=4, n_obj=2),
    ]


def _mcmop_ii1():
    return [
        _concept("C1_DTLZ3", DTLZ3, alpha=[1, 1], beta=[0, 2], n_var=3, n_obj=2),
        _concept("C2_DTLZ4", DTLZ4, alpha=[1, 1], beta=[1, 1], n_var=4, n_obj=2),
        _concept("C3_DTLZ5", DTLZ5, alpha=[1, 1], beta=[2, 0], n_var=4, n_obj=2),
        _concept("C4_WFG5", WFG5, alpha=[1, 1], beta=[1, 1], n_var=5, n_obj=2, k=4),
        _concept("C5_WFG6", WFG6, alpha=[1, 1], beta=[1, 0.2], n_var=5, n_obj=2, k=4),  # D3->5
    ]


def _mcmop_ii2():
    return [
        _concept("C1_DTLZ4", DTLZ4, alpha=[1, 1], beta=[-0.2, -0.3], n_var=4, n_obj=2),
        _concept("C2_ZDT2", ZDT2, alpha=[1, 1], beta=[0.4, -0.5], n_var=5),
        _concept("C3_DTLZ2", DTLZ2, alpha=[1, 1], beta=[-0.4, 0.3], n_var=3, n_obj=2),
        _concept("C4_ZDT6", ZDT6, alpha=[1, 1], beta=[0, 0], n_var=5),
        _concept("C5_DTLZ3", DTLZ3, alpha=[1, 1], beta=[0.3, 0.3], n_var=3, n_obj=2),
    ]


def _mcmop_ii4():
    return [
        _concept("C1_CDTLZ2", CDTLZ2, alpha=[1, 1], beta=[-0.3, -0.4], n_var=4, n_obj=2),
        _concept("C2_ZDT1", ZDT1, alpha=[1, 1], beta=[0.7, -0.8], n_var=5),
        _concept("C3_ZDT4", ZDT4, alpha=[1, 1], beta=[-0.7, 0.5], n_var=5),
        _concept("C4_IDTLZ2", IDTLZ2, alpha=[1, 1], beta=[0.3, 0.3], n_var=4, n_obj=2),
        _concept("C5_WFG1", WFG1, alpha=[1, 1], beta=[0.9, 0.8], n_var=5, n_obj=2, k=4),  # D4->5
    ]


def _mcmop_ii5():
    return [
        _concept("C1_DTLZ1", DTLZ1, alpha=[1, 1], beta=[1.5, 1.2], n_var=4, n_obj=2),
        _concept("C2_WFG3", WFG3, alpha=[1, 1], beta=[1, 1], n_var=6, n_obj=2, k=4),  # D5->6
        _concept("C3_UF7", UF7, alpha=[1, 1], beta=[1.8, 0.2], n_var=4),
        _concept("C4_MaF1", MaF1, alpha=[1, 1], beta=[1, 1], n_var=4, n_obj=2),
        _concept("C5_DTLZ1", DTLZ1, alpha=[1, 1], beta=[1.2, 1.5], n_var=3, n_obj=2),
    ]


def _mcmop_ii6():
    return [
        _concept("C1_DTLZ1", DTLZ1, alpha=[1, 1], beta=[-0.3, -0.4], n_var=4, n_obj=2),
        _concept("C2_WFG3", WFG3, alpha=[1, 1], beta=[0.7, -0.8], n_var=6, n_obj=2, k=4),  # D5->6
        _concept("C3_UF5", UF5, alpha=[1, 1], beta=[-0.7, 0.5], n_var=4),
        _concept("C4_UF6", UF6, alpha=[1, 1], beta=[0.3, 0.3], n_var=4),
        _concept("C5_UF7", UF7, alpha=[1, 1], beta=[0.9, 0.8], n_var=3),
    ]


def _mcmop_ii7():
    return [
        _concept("C1_DTLZ3", DTLZ3, alpha=[1, 1], beta=[0, 0], n_var=4, n_obj=2),
        _concept("C2_ZDT1", ZDT1, alpha=[1, 1], beta=[0.2, 0.2], n_var=5),
        _concept("C3_DTLZ2", DTLZ2, alpha=[1, 1], beta=[0.1, 0.1], n_var=4, n_obj=2),
        _concept("C4_DTLZ4", DTLZ4, alpha=[1, 1], beta=[0.3, 0.2], n_var=4, n_obj=2),
    ]


def _mcmop_ii8():
    return [
        _concept("C1_ZDT1", ZDT1, alpha=[1, 1], beta=[-0.3, -0.4], n_var=6),
        _concept("C2_ZDT2", ZDT2, alpha=[1, 1], beta=[0.3, -0.8], n_var=6),
        _concept("C3_DTLZ1", DTLZ1, alpha=[1, 1], beta=[-0.5, 0.7], n_var=4, n_obj=2),
        _concept("C4_DTLZ2", DTLZ2, alpha=[1, 1], beta=[-0.1, -0.2], n_var=4, n_obj=2),
        _concept("C5_DTLZ3", DTLZ3, alpha=[1, 1], beta=[-0.2, -0.1], n_var=3, n_obj=2),
    ]


def _mcmop_ii9():
    return [
        _concept("C1_WFG1", WFG1, alpha=[3.7, 13.5], beta=[-3.7, -1.6], n_var=5, n_obj=2, k=4),  # D4->5
        _concept("C2_ZDT2", ZDT2, alpha=[15.6, 38.7], beta=[0.9, 2.6], n_var=6),
        _concept("C3_WFG4", WFG4, alpha=[8.9, 6.8], beta=[-2.7, -0.4], n_var=5, n_obj=2, k=4),  # D3->5
        _concept("C4_WFG3", WFG3, alpha=[7.5, 5.8], beta=[4.2, 4.3], n_var=6, n_obj=2, k=4),  # D5->6
        _concept("C5_ZDT4", ZDT4, alpha=[5.6, 4.6], beta=[4.6, -1.9], n_var=6),
    ]


def _mcmop_iii2():
    return [
        _concept("C1_ZDT2", ZDT2, alpha=[1, 1], beta=[0, 4], n_var=6),
        _concept("C2_DTLZ2", DTLZ2, alpha=[1, 1], beta=[1, 3], n_var=5, n_obj=2),
        _concept("C3_DTLZ3", DTLZ3, alpha=[1, 1], beta=[2, 2], n_var=3, n_obj=2),
        _concept("C4_WFG4", WFG4, alpha=[1, 1], beta=[1.5, 1], n_var=5, n_obj=2, k=4),  # D4->5
        _concept("C5_WFG5", WFG5, alpha=[1, 1], beta=[2.5, 0], n_var=5, n_obj=2, k=4),
    ]


def _mcmop_iii3():
    return [
        _concept("C1_ZDT1", ZDT1, alpha=[1, 1], beta=[-0.2, 0.2], n_var=6),
        _concept("C2_CDTLZ2", CDTLZ2, alpha=[1, 1], beta=[-0.8, 0.8], n_var=5, n_obj=2),
        _concept("C3_IDTLZ2", IDTLZ2, alpha=[1, 1], beta=[0.5, -0.3], n_var=4, n_obj=2),
    ]


def _mcmop_iii4():
    return [
        _concept("C1_ZDT1", ZDT1, alpha=[1, 1], beta=[-0.2, 0.1], n_var=6),
        _concept("C2_MaF4", MaF4, alpha=[1, 1], beta=[-0.8, 0.8], n_var=5, n_obj=2),
        _concept("C3_IDTLZ2", IDTLZ2, alpha=[1, 1], beta=[0.5, -0.4], n_var=4, n_obj=2),
    ]


def _mcmop_iii5():
    return [
        _concept("C1_DTLZ1", DTLZ1, alpha=[1, 1], beta=[4, 0], n_var=4, n_obj=2),
        _concept("C2_WFG3", WFG3, alpha=[1, 1], beta=[2, 0.5], n_var=6, n_obj=2, k=4),  # D5->6
        _concept("C3_MaF1", MaF1, alpha=[1, 1], beta=[2, 2.5], n_var=4, n_obj=2),
        _concept("C4_UF7", UF7, alpha=[1, 1], beta=[1, 3.5], n_var=5),
    ]


def _mcmop_iii6():
    betas = [[4, 0], [3, 1], [2, 2], [1, 3]]
    return [
        _concept(f"C{i+1}_DTLZ1", DTLZ1, alpha=[1, 1], beta=betas[i], n_var=4, n_obj=2)
        for i in range(4)
    ]


def _mcmop_iii7():
    return [
        _concept("C1_WFG4", WFG4, alpha=[1, 1], beta=[0, 1.5], n_var=5, n_obj=2, k=4),  # D4->5
        _concept("C2_DTLZ1", DTLZ1, alpha=[1, 1], beta=[2, 1], n_var=4, n_obj=2),
        _concept("C3_CDTLZ2", CDTLZ2, alpha=[1, 1], beta=[2.3, 0.2], n_var=5, n_obj=2),
        _concept("C4_DTLZ6", DTLZ6, alpha=[1, 1], beta=[3.3, -0.8], n_var=5, n_obj=2),
    ]


def _mcmop_iii8():
    return [
        _concept("C1_WFG4", WFG4, alpha=[1, 1], beta=[-0.5, -0.3], n_var=5, n_obj=2, k=4),  # D4->5
        _concept("C2_ZDT3", ZDT3, alpha=[1, 1], beta=[0.5, 0.7], n_var=6),
        _concept("C3_WFG5", WFG5, alpha=[1, 1], beta=[0.1, -0.7], n_var=5, n_obj=2, k=4),
        _concept("C4_CDTLZ2", CDTLZ2, alpha=[1, 1], beta=[-0.8, 0], n_var=5, n_obj=2),
    ]


def _mcmop_iii9():
    return [
        _concept("C1_DTLZ3", DTLZ3, alpha=[60.9, 6.1], beta=[-47.8, 30.4], n_var=4, n_obj=2),
        _concept("C2_WFG5", WFG5, alpha=[9, 54.6], beta=[52, -33.1], n_var=6, n_obj=2, k=4),
        _concept("C3_WFG1", WFG1, alpha=[9.7, 9.1], beta=[-56.9, 34.9], n_var=5, n_obj=2, k=4),
    ]


def _mcmop_i5():
    return [
        _concept("C1_DTLZ2", DTLZ2, alpha=[1, 1], beta=[0.3, 0], n_var=4, n_obj=2),
        _concept("C2_ZDT1", ZDT1, alpha=[1, 1], beta=[0.9, -0.7], n_var=3),
        _concept("C3_WFG4", WFG4, alpha=[1, 1], beta=[0, -0.5], n_var=5, n_obj=2, k=4),
        _concept("C4_DTLZ4", DTLZ4, alpha=[1, 1], beta=[0.1, 0], n_var=3, n_obj=2),
        _concept("C5_WFG1", WFG1, alpha=[1, 1], beta=[-0.9, -0.9], n_var=5, n_obj=2, k=4),
    ]


def _mcmop_i6():
    return [
        _concept("C1_DTLZ7", DTLZ7, alpha=[1, 1], beta=[0.3, 0.7], n_var=4, n_obj=2),
        _concept("C2_ZDT1", ZDT1, alpha=[1, 1], beta=[0.8, -0.5], n_var=5),
        _concept("C3_DTLZ2", DTLZ2, alpha=[1, 1], beta=[0, -0.2], n_var=3, n_obj=2),
        _concept("C4_DTLZ4", DTLZ4, alpha=[1, 1], beta=[0.1, 0.8], n_var=3, n_obj=2),
        _concept("C5_ZDT3", ZDT3, alpha=[1, 1], beta=[-0.7, -0.9], n_var=5),
    ]


def _mcmop_ii3():
    betas = [[1, 1], [-0.5, -0.6], [-0.7, -0.4], [0.2, 0.6]]
    return [
        _concept(f"C{i+1}_ZDT4", ZDT4, alpha=[1, 1], beta=betas[i], n_var=5)
        for i in range(4)
    ]


def _mcmop_iii1():
    return [
        _concept("C1_ZDT2", ZDT2, alpha=[1, 1], beta=[0, 4], n_var=6),
        _concept("C2_DTLZ2", DTLZ2, alpha=[1, 1], beta=[1, 3], n_var=5, n_obj=2),
        _concept("C3_DTLZ3", DTLZ3, alpha=[1, 1], beta=[2, 2], n_var=3, n_obj=2),
        _concept("C4_DTLZ4", DTLZ4, alpha=[1, 1], beta=[3, 1], n_var=4, n_obj=2),
        _concept("C5_DTLZ5", DTLZ5, alpha=[1, 1], beta=[4, 0], n_var=5, n_obj=2),
    ]


def _mcmop_iii10():
    return [
        _concept("C1_DTLZ5", DTLZ5, alpha=[1, 1, 1], beta=[0, 0, 1], n_var=6, n_obj=3),
        _concept("C2_DTLZ3", DTLZ3, alpha=[1, 1, 1], beta=[0.7, 0.7, 0], n_var=6, n_obj=3),
        _concept("C3_DTLZ2", DTLZ2, alpha=[1, 1, 1], beta=[0.1, 0.1, 1], n_var=6, n_obj=3),
    ]


def _mcmop_mcwb():
    """Multi-Concept Welded Beam problem (Kenny, Ray & Singh, EMO'25) -- a real
    constrained engineering design problem, unlike the other 25 synthetic MCMOP
    instances. Each concept is a distinct cross-section design for a cantilevered
    welded beam (cost vs. tip deflection), with its own physical constraints
    (weld shear stress, normal stress, buckling, geometry). No alpha/beta shift
    needed: concepts already share the same physical objective space."""
    from mcmop.mcwb_concepts import (MCWB_EquilateralTBeam, MCWB_HollowRectangular,
                                      MCWB_SolidRectangular, MCWB_SquareChannel,
                                      MCWB_TaperedChannel)

    return [
        _concept("C1_SolidRectangular", MCWB_SolidRectangular, alpha=[1, 1], beta=[0, 0]),
        _concept("C2_HollowRectangular", MCWB_HollowRectangular, alpha=[1, 1], beta=[0, 0]),
        _concept("C3_EquilateralTBeam", MCWB_EquilateralTBeam, alpha=[1, 1], beta=[0, 0]),
        _concept("C4_SquareChannel", MCWB_SquareChannel, alpha=[1, 1], beta=[0, 0]),
        _concept("C5_TaperedChannel", MCWB_TaperedChannel, alpha=[1, 1], beta=[0, 0]),
    ]


MCMOP_REGISTRY: dict[str, Callable[[], list]] = {
    "MCMOP_I1": _mcmop_i1,
    "MCMOP_I2": _mcmop_i2,
    "MCMOP_I3": _mcmop_i3,
    "MCMOP_I4": _mcmop_i4,
    "MCMOP_I5": _mcmop_i5,
    "MCMOP_I6": _mcmop_i6,
    "MCMOP_I7": _mcmop_i7,
    "MCMOP_II1": _mcmop_ii1,
    "MCMOP_II2": _mcmop_ii2,
    "MCMOP_II3": _mcmop_ii3,
    "MCMOP_II4": _mcmop_ii4,
    "MCMOP_II5": _mcmop_ii5,
    "MCMOP_II6": _mcmop_ii6,
    "MCMOP_II7": _mcmop_ii7,
    "MCMOP_II8": _mcmop_ii8,
    "MCMOP_II9": _mcmop_ii9,
    "MCMOP_III1": _mcmop_iii1,
    "MCMOP_III2": _mcmop_iii2,
    "MCMOP_III3": _mcmop_iii3,
    "MCMOP_III4": _mcmop_iii4,
    "MCMOP_III5": _mcmop_iii5,
    "MCMOP_III6": _mcmop_iii6,
    "MCMOP_III7": _mcmop_iii7,
    "MCMOP_III8": _mcmop_iii8,
    "MCMOP_III9": _mcmop_iii9,
    "MCMOP_III10": _mcmop_iii10,
    "MCMOP_MCWB": _mcmop_mcwb,
}

# NFE_max multiplier (of sum of initial population sizes), from Table 6.
_MULT_50 = ["MCMOP_I1", "MCMOP_I2", "MCMOP_I7", "MCMOP_II2"]  # (I8 also 50x in the paper; out of scope, 3-obj)
_MULT_100 = ["MCMOP_I6", "MCMOP_II1", "MCMOP_III1", "MCMOP_III3"]
_MULT_200 = ["MCMOP_I3", "MCMOP_II3", "MCMOP_II4", "MCMOP_II5", "MCMOP_II6", "MCMOP_II7",
             "MCMOP_II8", "MCMOP_III4", "MCMOP_III6", "MCMOP_III7",
             "MCMOP_MCWB"]  # MCMOP_MCWB isn't in the paper's Table 6 (it's from a
             # separate paper); 200x chosen to match similarly sized problems (n_var 4-6, 5 concepts)
_MULT_300 = ["MCMOP_I4", "MCMOP_I5", "MCMOP_II9", "MCMOP_III2", "MCMOP_III5", "MCMOP_III8",
             "MCMOP_III9", "MCMOP_III10"]  # (II10 also 300x in the paper; out of scope, 3-obj)
NFE_MULTIPLIER: dict[str, int] = {}
for _name in _MULT_50:
    NFE_MULTIPLIER[_name] = 50
for _name in _MULT_100:
    NFE_MULTIPLIER[_name] = 100
for _name in _MULT_200:
    NFE_MULTIPLIER[_name] = 200
for _name in _MULT_300:
    NFE_MULTIPLIER[_name] = 300


def build_concepts(problem_name: str) -> list[Concept]:
    if problem_name not in MCMOP_REGISTRY:
        raise KeyError(f"Unknown MCMOP problem '{problem_name}'. Known: {list(MCMOP_REGISTRY)}")
    return MCMOP_REGISTRY[problem_name]()
