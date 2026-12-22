"""Solvers: HiGHS for the linear programs (multi-period OPF, MPC, myopic OPF) and Clarabel, an interior-point solver, for the
quadratic program of the decoder."""
import numpy as np
import scipy.sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
import clarabel

MILP_TIME = 60                     # s
HIGHS = dict(method="highs", options=dict(presolve=True, dual_feasibility_tolerance=1e-8, primal_feasibility_tolerance=1e-8))


def solve_lp(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, lb=None, ub=None, integrality=None):
    """min c x s.t. A_ub x <= b_ub, A_eq x = b_eq, lb <= x <= ub (sparse matrices). With integrality (1 = integer), the
    problem is solved as a MILP. Returns x, or raises if the problem is not solved to optimality."""
    n = len(c)
    lb = np.full(n, -np.inf) if lb is None else lb
    ub = np.full(n, np.inf) if ub is None else ub
    if integrality is None:
        for options in (HIGHS, dict(method="highs-ipm"), dict(method="highs-ds", options=dict(presolve=False))):
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=np.c_[lb, ub], **options)
            if res.status == 0 and res.x is not None:        # rarely, HiGHS stops without a status: other algorithms then
                break
    else:
        cons = []
        if A_ub is not None:
            cons.append(LinearConstraint(A_ub, -np.inf, b_ub))
        if A_eq is not None:
            cons.append(LinearConstraint(A_eq, b_eq, b_eq))
        res = milp(c, constraints=cons, integrality=integrality, bounds=Bounds(lb, ub),
                   options=dict(mip_rel_gap=1e-5, time_limit=MILP_TIME))
        if res.x is not None and res.status == 1:            # time limit: the best solution found
            return res.x
    if res.status != 0 or res.x is None:
        raise RuntimeError(f"LP not solved: {res.message}")
    return res.x


def solve_qp(P, q, A, l, u):
    """min 1/2 x'Px + q'x s.t. l <= A x <= u (P symmetric positive semidefinite, A sparse; infinite bounds allowed). Returns x,
    or None if the solver fails."""
    A = sp.csr_matrix(A)
    up, low = np.isfinite(u), np.isfinite(l)
    G = sp.vstack([A[up], -A[low]], format="csc")
    h = np.r_[u[up], -l[low]]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_iter = 200
    sol = clarabel.DefaultSolver(sp.csc_matrix(sp.triu(P)), q, G, h, [clarabel.NonnegativeConeT(len(h))], settings).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        return None
    return np.asarray(sol.x)
