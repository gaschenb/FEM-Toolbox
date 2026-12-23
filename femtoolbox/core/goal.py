"""Goal-oriented error estimation: dual-weighted residuals for a linear quantity of interest J(u)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from femtoolbox.core.assembly import assemble, assemble_volume
from femtoolbox.core.basis import get_basis
from femtoolbox.core.expr import Expr
from femtoolbox.core.linalg import Factorization
from femtoolbox.core.pde import PDE
from femtoolbox.core.solution import FEMSolution
from femtoolbox.core.space import FunctionSpace


@dataclass
class GoalEstimate:
    value: float              # J(u_h)
    error: float              # signed estimate of J(u) - J(u_h)
    indicators: np.ndarray    # per cell, >= 0; their sum bounds |error|
    dual: FEMSolution         # adjoint solution in the enriched space

    @property
    def corrected(self) -> float:
        return self.value + self.error


def _prolong(sol: FEMSolution, fine: FunctionSpace) -> np.ndarray:
    """The CG function u_h written in the Lagrange basis of a higher degree on the same mesh."""
    p, q = sol.space.degree, fine.degree
    T = get_basis(p, "lagrange").eval(get_basis(q, "lagrange").nodes)
    out = np.empty(fine.ndofs)
    out[fine.cell_dofs] = sol.values[sol.space.cell_dofs] @ T.T
    return out


def _marker_function(space: FunctionSpace, marker: str) -> np.ndarray:
    mesh = space.mesh
    eids = mesh.boundary_edge_ids
    if marker not in ("", "all"):
        eids = eids[mesh.edge_markers == marker]
        if not len(eids):
            raise ValueError(f"goal: no boundary piece called {marker!r}; have {', '.join(mesh.boundary_marker_names())}")
    chi = np.zeros(space.ndofs)
    chi[np.unique(space.edge_dofs[eids])] = 1.0
    return chi


def dual_weighted_residual(sol: FEMSolution, pde: PDE, goal: str, bcs=None, supg: bool = False,
                           solver: str = "auto") -> GoalEstimate:
    """Estimate J(u) - J(u_h) and say which cells cause it.

    goal: a weight g(x, y), so that J(u) = int g u dx, or ``flux:marker`` for the outward flux through a boundary
    piece, J(u) = int -(A grad u).n ds, taken from the residual as in ``boundary_flux``.

    The adjoint problem is solved with degree p+1 on the same mesh. The residual tested with z - I_p z is split over
    the degrees of freedom and shared between the cells around each one.
    """
    space = sol.space
    if space.method != "CG":
        raise ValueError("goal-oriented estimation needs CG")
    if pde.is_nonlinear:
        raise ValueError("goal-oriented estimation needs a linear PDE")
    if space.degree > 7:
        raise ValueError("goal-oriented estimation solves the adjoint with degree p+1, so it needs p <= 7")
    fine = FunctionSpace(space.mesh, "CG", space.degree + 1, "lagrange")
    res = assemble(fine, pde, bcs, supg=supg)
    uf = _prolong(sol, fine)
    r = res.F - res.K @ uf
    goal = str(goal).strip()
    if goal.lower().startswith("flux:"):
        marker = goal.split(":", 1)[1].strip().lower()
        K, _, F = assemble_volume(fine, pde, want_M=False)     # no boundary terms: these are what the flux measures
        chi = _prolong(FEMSolution(space, _marker_function(space, marker), sol.info), fine)
        j = -(K.T @ chi)
        value = float(chi @ F + j @ uf)
    else:
        weight = PDE.linear_second_order(source=Expr(goal))
        _, _, j = assemble_volume(fine, weight, want_K=False, want_M=False)
        value = float(j @ uf)
    free = np.ones(fine.ndofs, bool)
    free[res.dirichlet_dofs] = False
    f, d = np.flatnonzero(free), res.dirichlet_dofs
    KT = res.K.T.tocsr()
    z = np.zeros(fine.ndofs)
    fac = Factorization(KT[f][:, f], solver, pde.is_symmetric and not supg)
    z[f] = fac.solve(j[f])
    contrib = np.zeros(fine.ndofs)
    # the part of z that the discrete space already contains gives no residual, so take it out before splitting
    coarse = np.zeros(space.ndofs)
    lat = get_basis(space.degree, "lagrange").nodes
    coarse[space.cell_dofs] = z[fine.cell_dofs] @ get_basis(fine.degree, "lagrange").eval(lat).T
    w = z - _prolong(FEMSolution(space, coarse, sol.info), fine)
    contrib[f] = r[f] * w[f]
    if len(d):                                    # Dirichlet data that u_h only interpolates
        contrib[d] = (j[d] - (KT[d] @ z)) * (res.dirichlet_values - uf[d])
    error = float(r[f] @ z[f] + contrib[d].sum())
    share = np.bincount(fine.cell_dofs.ravel(), minlength=fine.ndofs)
    eta = (np.abs(contrib) / share)[fine.cell_dofs].sum(1)
    return GoalEstimate(value, error, eta, FEMSolution(fine, z, sol.info))
