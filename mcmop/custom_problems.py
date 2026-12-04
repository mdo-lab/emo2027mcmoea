"""Test problems not natively shipped by pymoo, translated directly from PlatEMO's
MATLAB reference implementation (BIMK/PlatEMO, Problems/Multi-objective optimization/
{DTLZ,MaF,UF}/*.m) since the benchmark paper's test suite was itself built and
evaluated using PlatEMO. Only the M=2 (bi-objective) case is implemented, matching
how each of these concepts is used in the MCMOP suite.
"""
import numpy as np
from pymoo.core.problem import Problem


def _dtlz2_direction(theta: np.ndarray) -> np.ndarray:
    """theta: (n, 1) in [0, pi/2]. Returns (n, 2) = [cos(theta), sin(theta)]."""
    return np.column_stack([np.cos(theta[:, 0]), np.sin(theta[:, 0])])


def _maf1_direction(x_pos: np.ndarray) -> np.ndarray:
    """x_pos: (n, 1) in [0, 1]. Returns (n, 2) = [x, 1-x]."""
    x = x_pos[:, 0]
    return np.column_stack([x, 1 - x])


class CDTLZ2(Problem):
    """Convex DTLZ2 (Deb & Jain 2014), M=2: f1=((1+g)cos(x0*pi/2))^4, f2=((1+g)sin(x0*pi/2))^2."""

    def __init__(self, n_var: int, n_obj: int = 2):
        assert n_obj == 2, "CDTLZ2 concept only implemented for the bi-objective MCMOP case"
        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, X, out, *args, **kwargs):
        g = np.sum((X[:, 1:] - 0.5) ** 2, axis=1)
        theta = X[:, :1] * np.pi / 2
        d = _dtlz2_direction(theta)
        F = (1 + g)[:, None] * d
        out["F"] = np.column_stack([F[:, 0] ** 4, F[:, 1] ** 2])

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, np.pi / 2, n_pareto_points)
        return np.column_stack([np.cos(t) ** 4, np.sin(t) ** 2])


class IDTLZ2(Problem):
    """Inverted DTLZ2 (Jain & Deb 2014), M=2: f1=(1+g)(1-cos(x0*pi/2)), f2=(1+g)(1-sin(x0*pi/2))."""

    def __init__(self, n_var: int, n_obj: int = 2):
        assert n_obj == 2, "IDTLZ2 concept only implemented for the bi-objective MCMOP case"
        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, X, out, *args, **kwargs):
        g = np.sum((X[:, 1:] - 0.5) ** 2, axis=1)
        theta = X[:, :1] * np.pi / 2
        d = _dtlz2_direction(theta)
        out["F"] = (1 + g)[:, None] * (1 - d)

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, np.pi / 2, n_pareto_points)
        return np.column_stack([1 - np.cos(t), 1 - np.sin(t)])


class MaF1(Problem):
    """Inverted DTLZ1 (Cheng et al. 2017), M=2: f1=(1+g)(1-x0), f2=(1+g)x0."""

    def __init__(self, n_var: int, n_obj: int = 2):
        assert n_obj == 2, "MaF1 concept only implemented for the bi-objective MCMOP case"
        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, X, out, *args, **kwargs):
        g = np.sum((X[:, 1:] - 0.5) ** 2, axis=1)
        d = _maf1_direction(X[:, :1])
        out["F"] = (1 + g)[:, None] * (1 - d)

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, 1, n_pareto_points)
        return np.column_stack([1 - t, t])


class MaF4(Problem):
    """Inverted & scaled DTLZ3 (Cheng et al. 2017), M=2:
    f1=2(1+g)(1-cos(x0*pi/2)), f2=4(1+g)(1-sin(x0*pi/2))."""

    def __init__(self, n_var: int, n_obj: int = 2):
        assert n_obj == 2, "MaF4 concept only implemented for the bi-objective MCMOP case"
        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=0.0, xu=1.0, vtype=float)

    def _evaluate(self, X, out, *args, **kwargs):
        Xd = X[:, 1:] - 0.5
        g = 100 * (self.n_var - self.n_obj + 1 + np.sum(Xd ** 2 - np.cos(20 * np.pi * Xd), axis=1))
        theta = X[:, :1] * np.pi / 2
        d = _dtlz2_direction(theta)
        F = (1 + g)[:, None] * (1 - d)
        out["F"] = F * np.array([2.0, 4.0])

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, np.pi / 2, n_pareto_points)
        return np.column_stack([2 * (1 - np.cos(t)), 4 * (1 - np.sin(t))])


class _UFBase(Problem):
    """Shared machinery for the CEC'09 UF suite: x0 in [0,1], x[1:] in [-1,1]."""

    def __init__(self, n_var: int):
        xl = np.concatenate([[0.0], np.full(n_var - 1, -1.0)])
        xu = np.ones(n_var)
        super().__init__(n_var=n_var, n_obj=2, n_constr=0, xl=xl, xu=xu, vtype=float)

    def _y_matrix(self, X):
        d = self.n_var
        j = np.arange(1, d + 1)  # 1-indexed column numbers, as in the MATLAB source
        return X - np.sin(6 * np.pi * X[:, :1] + j[None, :] * np.pi / d)

    def _idx_j1_j2(self):
        d = self.n_var
        j1 = np.arange(2, d, 2)  # 0-indexed; corresponds to MATLAB's 3:2:D
        j2 = np.arange(1, d, 2)  # 0-indexed; corresponds to MATLAB's 2:2:D
        return j1, j2

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, 1, n_pareto_points)
        return np.column_stack([t, 1 - t])


class UF5(_UFBase):
    def _evaluate(self, X, out, *args, **kwargs):
        Y = self._y_matrix(X)
        hY = 2 * Y ** 2 - np.cos(4 * np.pi * Y) + 1
        j1, j2 = self._idx_j1_j2()
        x0 = X[:, 0]
        base = (1 / 20 + 0.1) * np.abs(np.sin(20 * np.pi * x0))
        f1 = x0 + base + 2 * hY[:, j1].mean(axis=1)
        f2 = (1 - x0) + base + 2 * hY[:, j2].mean(axis=1)
        out["F"] = np.column_stack([f1, f2])

    def _calc_pareto_front(self, n_pareto_points=21, *args, **kwargs):
        t = np.arange(21) / 20
        return np.column_stack([t, 1 - t])


class UF6(_UFBase):
    def _evaluate(self, X, out, *args, **kwargs):
        Y = self._y_matrix(X)
        j1, j2 = self._idx_j1_j2()
        x0 = X[:, 0]
        base = np.maximum(0.0, 2 * (1 / 4 + 0.1) * np.sin(4 * np.pi * x0))

        def term(j):
            j_1indexed = j + 1
            quad = 4 * np.sum(Y[:, j] ** 2, axis=1)
            cosprod = 2 * np.prod(np.cos(20 * Y[:, j] * np.pi / np.sqrt(j_1indexed)[None, :]), axis=1)
            return 2 / len(j) * (quad - cosprod + 2)

        f1 = x0 + base + term(j1)
        f2 = (1 - x0) + base + term(j2)
        out["F"] = np.column_stack([f1, f2])

    def _calc_pareto_front(self, n_pareto_points=100, *args, **kwargs):
        t = np.linspace(0, 1, n_pareto_points)
        mask = ((t > 0) & (t < 0.25)) | ((t > 0.5) & (t < 0.75))
        t = t[~mask]
        return np.column_stack([t, 1 - t])


class UF7(_UFBase):
    def _evaluate(self, X, out, *args, **kwargs):
        Y = self._y_matrix(X)
        j1, j2 = self._idx_j1_j2()
        x0p2 = np.sign(X[:, 0]) * np.abs(X[:, 0]) ** 0.2  # guard against tiny negative FP noise
        f1 = x0p2 + 2 * (Y[:, j1] ** 2).mean(axis=1)
        f2 = (1 - x0p2) + 2 * (Y[:, j2] ** 2).mean(axis=1)
        out["F"] = np.column_stack([f1, f2])
