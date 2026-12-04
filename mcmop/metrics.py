"""HV / IGD+ computation against a problem's reference PF, at NFE checkpoints."""
import numpy as np
from pymoo.indicators.hv import HV
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

from mcmop.mco_framework import RunResult
from mcmop.reference_pf import ideal_nadir


def _nd_filter(F: np.ndarray, CV: np.ndarray = None) -> np.ndarray:
    """Non-dominated filter. When CV is given (constrained problems), it's
    feasibility-first, matching pymoo's own constrained-domination convention
    (mirrors mco_framework.nd_contribution_fractions): if any feasible point
    exists, only feasible points can be non-dominated; otherwise, the front is
    computed among the least-CV-violating points. CV all-zero (or omitted,
    every unconstrained problem) reduces to the plain F-only ND filter."""
    nds = NonDominatedSorting()
    if CV is None:
        idx = nds.do(F, only_non_dominated_front=True)
        return F[idx]

    feasible_idx = np.where(CV <= 0)[0]
    if len(feasible_idx) > 0:
        idx = feasible_idx[nds.do(F[feasible_idx], only_non_dominated_front=True)]
    else:
        candidates = np.where(CV == CV.min())[0]
        idx = candidates[nds.do(F[candidates], only_non_dominated_front=True)]
    return F[idx]


def compute_checkpoint_metrics(run_result: RunResult, reference_pf: np.ndarray) -> dict:
    """Returns {fraction: {"hv": float, "igd_plus": float, "nfe": int, "cycle": int}}."""
    ideal, nadir = ideal_nadir(reference_pf)
    span = nadir - ideal
    span[span == 0] = 1.0  # guard degenerate objective ranges

    ref_norm = (reference_pf - ideal) / span
    n_obj = reference_pf.shape[1]
    hv_indicator = HV(ref_point=np.full(n_obj, 1.1))
    igd_indicator = IGDPlus(pf=ref_norm)

    out = {}
    for frac, ckpt in run_result.checkpoints.items():
        F_pooled = ckpt["F_pooled"]
        F_nd = _nd_filter(F_pooled, ckpt.get("CV_pooled"))
        F_norm = (F_nd - ideal) / span
        F_norm_clipped = np.clip(F_norm, None, 1.1)  # HV ref point guard
        out[frac] = {
            "hv": float(hv_indicator(F_norm_clipped)),
            "igd_plus": float(igd_indicator(F_norm)),
            "nfe": ckpt["nfe"],
            "cycle": ckpt["cycle"],
            "n_nd": len(F_nd),
        }
    return out
