"""Multi-period optimal power flow (MPOPF) of a cluster, the problem of the paper.

The cluster minimizes the cost of the energy that it exchanges with the upstream grid at the day-ahead price, plus the degradation
of its BESSs, subject to the AC power flow, the voltage limits, the branch ratings, the transport capacity at the PCC and the power
and energy limits of the devices, over one day. The stored energy at the end of the day is valued at the mean price of the day. The problem is solved by successive
linear programming (SLP): the power flow is linearized around the current operating point with the sensitivities of the Jacobian,
the linear program (LP) is solved within a trust region, and the AC power flow is solved again at the new set-points.

    sol = solve_mpopf(cl, profiles, E_init)        # perfect foresight: the set-points that the policy learns from

The same LP is solved over the remaining time intervals with forecasts (model predictive control, MPC) and over a single time
interval (myopic OPF) in comparison.py. aggregate_dispatch is the economic dispatch of the BESSs without the grid (one aggregate
BESS), which the policy of JEDI receives as context. Set-points: BESS injection p (discharge > 0) and PV curtailment c, both in MW.
"""
import numpy as np
import scipy.sparse as sp

from JEDI import networks as nw
from JEDI.solver import solve_lp

C_DEG = 10.0                  # EUR/MWh, degradation of the BESSs per MWh charged or discharged
C_CURT = 0.0                  # EUR/MWh, curtailment, in addition to the value of the energy that is not injected
PENALTY = 1e6                 # EUR per p.u. and time interval, violation of a voltage limit or a branch rating (slack)
MARGIN = (0.001, 0.005, 0.005)      # tolerance for the linearization error: voltage (p.u.), branch and PCC (share of the rating)
MAX_ITER = 8                  # SLP iterations
TOL_STEP, TOL_COST = 1e-3, 1e-5     # convergence: largest change of a set-point (share of the rating) or relative change of the cost


def terminal_value(price):
    """Value of the energy stored at the end of the day (EUR/MWh): the mean price of the day."""
    return float(np.mean(price))


def linearize(cl, load_p, load_q, pv_avail, p, c, V0=None):
    """AC power flow at the set-points p (K, B) and c (K, G), and its sensitivities to the injections of the BESSs and PV units
    (columns: BESSs, then PV units)."""
    pf = nw.power_flow(cl, load_p, load_q, pv=pv_avail - c, bess=p, V0=V0)
    pf["sens"] = nw.sensitivities(cl, pf["Vc"], np.r_[cl.bess_bus, cl.pv_bus].astype(int))
    return pf


class Window:
    """Linear program of the MPOPF over K time intervals, linearized around the operating point pf (see linearize) with the
    set-points p0 (K, B) and c0 (K, G).

    Variables (MW, MWh), in this order: charging pc and discharging pd (B, K), stored energy E at the end of each time interval
    (B, K), curtailment c (G, K) and the largest violation of the upper and lower voltage limits, of the branch ratings and of the
    PCC capacity in each time interval (4, K). All are scaled by their ratings inside the LP. grid=False leaves out all grid
    limits (copper plate)."""

    def __init__(self, cl, price, pv_avail, E_init, pf, p0, c0, rho=None, value=None, margin=MARGIN, integer=False,
                 c_deg=C_DEG, grid=True):
        B, G, K = cl.B, cl.G, len(price)
        self.cl, self.K = cl, K
        dt = nw.DT
        n_var = 3 * B * K + G * K + 4 * K
        self.idx = dict(pc=np.arange(B * K).reshape(B, K), pd=B * K + np.arange(B * K).reshape(B, K),
                        E=2 * B * K + np.arange(B * K).reshape(B, K), c=3 * B * K + np.arange(G * K).reshape(G, K),
                        s=3 * B * K + G * K + np.arange(4 * K).reshape(4, K))
        ix = self.idx
        scale = np.ones(n_var)
        scale[ix["pc"]] = scale[ix["pd"]] = cl.bess_power[:, None]
        scale[ix["E"]] = cl.bess_energy[:, None]
        scale[ix["c"]] = np.maximum(cl.pv_rating, 1e-9)[:, None]

        # bounds
        lb, ub = np.zeros(n_var), np.full(n_var, np.inf)
        ub[ix["pc"]] = ub[ix["pd"]] = cl.bess_power[:, None]
        lb[ix["E"]], ub[ix["E"]] = cl.e_min[:, None], cl.e_max[:, None]
        ub[ix["c"]] = pv_avail.T
        if rho is not None:                                             # trust region of the curtailment
            lb[ix["c"]] = np.maximum(0, c0.T - rho * cl.pv_rating[:, None])
            ub[ix["c"]] = np.minimum(pv_avail.T, c0.T + rho * cl.pv_rating[:, None])

        # energy balance: E[k] - E[k-1] - dt eta_c pc[k] + dt/eta_d pd[k] = 0, with E[-1] = E_init
        rows = np.arange(B * K)
        A_eq = sp.coo_matrix((np.r_[np.ones(B * K), -np.ones(B * (K - 1)), -dt * cl.eta_c * np.ones(B * K),
                                    dt / cl.eta_d * np.ones(B * K)],
                              (np.r_[rows, ix["E"][:, 1:].ravel() - 2 * B * K, rows, rows],
                               np.r_[ix["E"].ravel(), ix["E"][:, :-1].ravel(), ix["pc"].ravel(), ix["pd"].ravel()])),
                             shape=(B * K, n_var))
        b_eq = np.zeros((B, K))
        b_eq[:, 0] = E_init
        b_eq = b_eq.ravel()

        # inequalities: grid limits (rows that cannot be reached within the bounds are left out) and the trust region
        S = pf["sens"]
        lo_inj = np.c_[-cl.bess_power[None] - p0, -(pv_avail - c0)]     # (K, B + G): range of the injection change
        hi_inj = np.c_[cl.bess_power[None] - p0, c0]
        if rho is not None:
            r = rho * np.r_[cl.bess_power, cl.pv_rating]
            lo_inj, hi_inj = np.maximum(lo_inj, -r), np.minimum(hi_inj, r)
        V_min, V_max = cl.v_limits
        groups = [(S["dV"][:, 1:], pf["V"][:, 1:], V_max - margin[0], 0),           # V <= V_max
                  (-S["dV"][:, 1:], -pf["V"][:, 1:], -(V_min + margin[0]), 1),      # -V <= -V_min
                  (S["dI"], pf["I"], 1 - margin[1], 2)]                             # I <= rating
        for sign, cap in zip((1, -1), cl.pcc_limits):                   # import and export at the PCC, relative to the capacity
            if np.isfinite(cap):
                groups.append((sign * S["dP"][:, None] / cap, sign * pf["P_pcc"][:, None] / cap, 1 - margin[2], 3))
        if not grid:
            groups = []
        rows_i, cols_i, vals_i, rhs = [], [], [], []
        n_row = 0
        inj0 = np.c_[p0, -c0]                                           # injections of the devices relative to no action
        for sens, y0, limit, slack in groups:
            reach = y0 + np.maximum(sens * lo_inj[:, None], sens * hi_inj[:, None]).sum(-1)    # (K, rows)
            k, n = np.nonzero(reach > limit - 1e-9)
            if len(k) == 0:
                continue
            coef = sens[k, n]                                           # (R, B + G), per MW of injection
            b = limit - y0[k, n] + (coef * inj0[k]).sum(-1)
            R = len(k)
            r_idx = n_row + np.arange(R)
            for j in range(B):                                          # injection pd - pc of BESS j
                rows_i += [r_idx, r_idx]
                cols_i += [ix["pd"][j, k], ix["pc"][j, k]]
                vals_i += [coef[:, j], -coef[:, j]]
            for g in range(G):                                          # injection -c of PV unit g
                rows_i.append(r_idx), cols_i.append(ix["c"][g, k]), vals_i.append(-coef[:, B + g])
            rows_i.append(r_idx), cols_i.append(ix["s"][slack, k]), vals_i.append(-np.ones(R))
            rhs.append(b)
            n_row += R
        if rho is not None:                                             # |pd - pc - p0| <= rho * rating
            for sign in (1, -1):
                r_idx = n_row + np.arange(B * K)
                rows_i += [r_idx, r_idx]
                cols_i += [ix["pd"].ravel(), ix["pc"].ravel()]
                vals_i += [sign * np.ones(B * K), -sign * np.ones(B * K)]
                rhs.append((rho * cl.bess_power[:, None] + sign * p0.T).ravel())
                n_row += B * K
        A_ub = sp.coo_matrix((np.concatenate(vals_i), (np.concatenate(rows_i), np.concatenate(cols_i))),
                             shape=(n_row, n_var)) if n_row else None
        b_ub = np.concatenate(rhs) if n_row else None

        # objective: energy at the PCC, degradation, curtailment, value of the stored energy at the end, violations
        cost = np.zeros(n_var)
        dP = S["dP"]                                                    # (K, B + G)
        cost[ix["pd"]] = (dt * price[None] * dP[:, :B].T) + dt * c_deg
        cost[ix["pc"]] = (-dt * price[None] * dP[:, :B].T) + dt * c_deg
        cost[ix["c"]] = -dt * price[None] * dP[:, B:].T + dt * C_CURT
        cost[ix["E"][:, -1]] -= 0.0 if value is None else value
        cost[ix["s"]] = PENALTY
        self.constant = dt * price @ (pf["P_pcc"] - (dP * inj0).sum(-1)) + (0.0 if value is None else value * E_init.sum())
        self.lp = dict(c=cost * scale, A_ub=None if A_ub is None else (A_ub.tocsr() @ sp.diags(scale)), b_ub=b_ub,
                       A_eq=A_eq.tocsr() @ sp.diags(scale), b_eq=b_eq, lb=lb / scale, ub=ub / scale)
        self.scale, self.integer = scale, integer
        self.negative = np.nonzero(price < 0)[0]                       # time intervals with binaries (integer=True)

    def solve(self):
        """Solve the LP; with integer=True, binaries keep each BESS from charging and discharging at the same time in the time
        intervals with a negative price (the only ones in which this can pay off)."""
        lp = self.lp
        if self.integer and len(self.negative):
            ix = self.idx
            pc, pd = ix["pc"][:, self.negative].ravel(), ix["pd"][:, self.negative].ravel()
            m, n = len(pc), len(lp["c"])
            u = np.arange(n, n + m)                                     # 1: charging allowed
            rows = np.arange(2 * m)
            extra = sp.coo_matrix((np.r_[np.ones(2 * m), -np.ones(m), np.ones(m)],
                                   (np.r_[rows, rows[:m], rows[m:]], np.r_[pc, pd, u, u])), shape=(2 * m, n + m))
            A_ub, b_ub = extra, np.r_[np.zeros(m), np.ones(m)]
            if lp["A_ub"] is not None:
                A_ub = sp.vstack([sp.hstack([lp["A_ub"], sp.csr_matrix((lp["A_ub"].shape[0], m))]), extra])
                b_ub = np.r_[lp["b_ub"], b_ub]
            A_eq = sp.hstack([lp["A_eq"], sp.csr_matrix((lp["A_eq"].shape[0], m))])
            x = solve_lp(np.r_[lp["c"], np.zeros(m)], A_ub.tocsr(), b_ub, A_eq.tocsr(), lp["b_eq"],
                         np.r_[lp["lb"], np.zeros(m)], np.r_[lp["ub"], np.ones(m)],
                         integrality=np.r_[np.zeros(n), np.ones(m)])[:n]
        else:
            x = solve_lp(lp["c"], lp["A_ub"], lp["b_ub"], lp["A_eq"], lp["b_eq"], lp["lb"], lp["ub"])
        x = x * self.scale
        ix = self.idx
        return dict(pc=x[ix["pc"]].T, pd=x[ix["pd"]].T, p=(x[ix["pd"]] - x[ix["pc"]]).T, E=x[ix["E"]].T, c=x[ix["c"]].T,
                    slack=x[ix["s"]].T, objective=float(self.lp["c"] @ (x / self.scale) + self.constant))


def cost_scale(cl, price):
    """Typical cost of the cluster over the horizon (EUR): its peak load at the mean absolute price."""
    return nw.DT * len(price) * np.abs(price).mean() * cl.load_p.sum()


def simultaneous(sol, cl, tol=1e-4):
    """Whether a BESS charges and discharges in the same time interval."""
    return bool((np.minimum(sol["pc"], sol["pd"]) > tol * cl.bess_power).any())


def slp(cl, load_p, load_q, pv_avail, price, E_init, value, p0=None, c0=None, V0=None, max_iter=MAX_ITER, rho0=0.5,
        margin=MARGIN, c_deg=C_DEG, grid=True, final_pf=True):
    """Successive linear programming over the K time intervals of the inputs (K, .). Starts at the set-points p0, c0 (default:
    no action), without a trust region in the first iteration. Returns the solution of the last LP and the AC power flow at its
    set-points (pf; final_pf=False skips this last power flow if it is not needed)."""
    K = len(price)
    p = np.zeros((K, cl.B)) if p0 is None else p0
    c = np.zeros((K, cl.G)) if c0 is None else c0
    pf = linearize(cl, load_p, load_q, pv_avail, p, c, V0)
    integer, previous, scale = False, None, cost_scale(cl, price)
    for it in range(max_iter):
        rho = None if it == 0 and p0 is None else rho0 * 0.5 ** max(it - 1, 0)
        sol = Window(cl, price, pv_avail, E_init, pf, p, c, rho, value, margin, integer, c_deg, grid).solve()
        if not integer and simultaneous(sol, cl):                       # only at strongly negative prices
            integer = True
            sol = Window(cl, price, pv_avail, E_init, pf, p, c, rho, value, margin, integer, c_deg, grid).solve()
        step = max(np.abs(sol["p"] - p).max(initial=0) / cl.bess_power.max(initial=1),
                   np.abs(sol["c"] - c).max(initial=0) / max(cl.pv_rating.max(initial=1), 1e-9))
        p, c = sol["p"], sol["c"]
        done = it == max_iter - 1 or step < TOL_STEP or (previous is not None and abs(sol["objective"] - previous) < TOL_COST * scale)
        if not done or final_pf:
            pf = linearize(cl, load_p, load_q, pv_avail, p, c, pf["Vc"])
        if done:
            break
        previous = sol["objective"]
    sol.update(pf=pf, iterations=it + 1, integer=integer)
    return sol


def solve_mpopf(cl, profiles, E_init, max_iter=MAX_ITER, c_deg=C_DEG, grid=True):
    """MPOPF of one day with perfect foresight: profiles from networks.day_profiles, E_init (B,) in MWh. grid=False: copper
    plate (the economic dispatch of the devices, which ignores the grid)."""
    load_p, load_q = cl.loads(profiles["load"])
    pv_avail = cl.pv_available(profiles["pv"])
    return slp(cl, load_p, load_q, pv_avail, profiles["price"], E_init, terminal_value(profiles["price"]),
               max_iter=max_iter, c_deg=c_deg, grid=grid)


def aggregate_dispatch(cl, price, E, value, c_deg=C_DEG, dt=nw.DT):
    """Economic dispatch of the BESSs of a cluster as one aggregate BESS over the time intervals of price (K,), from the stored
    energy E (B,), without the grid. Returns the power of the aggregate (K,) as a share of its rating (discharge > 0)."""
    K = len(price)
    P = cl.bess_power.sum()
    # variables: charging uc, discharging ud (K, share of P), stored energy (K, MWh)
    c = np.r_[dt * P * (price + c_deg), dt * P * (c_deg - price), np.zeros(K)]
    c[-1] -= value
    I = sp.eye(K)
    D = sp.eye(K) - sp.eye(K, k=-1)
    A_eq = sp.hstack([-dt * P * cl.eta_c * I, dt * P / cl.eta_d * I, D], format="csr")
    b_eq = np.zeros(K)
    b_eq[0] = E.sum()
    lb = np.r_[np.zeros(2 * K), np.full(K, cl.e_min.sum())]
    ub = np.r_[np.ones(2 * K), np.full(K, cl.e_max.sum())]
    x = solve_lp(c, A_eq=A_eq, b_eq=b_eq, lb=lb, ub=ub)
    return x[K:2 * K] - x[:K]
