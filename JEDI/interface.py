"""JEDI interface: the Jacobian-based encoder and decoder between a cluster and the latent space that all clusters share.

The measurements y of a cluster are the voltages of its buses, the signed active currents of its branches and the power at its
PCC; its set-points a are the powers of its BESSs. Both are normalized by their limits and ratings, so that the normalized
Jacobian J = Y^-1 (dy/da) A is dimensionless and -1 <= y <= 1 within the limits. The action space splits into

  channel 0, the aggregate: all devices at the same share of their rating. It sets the power at the PCC, and with it the cost.
  channels 1..k, the grid modes: redistributions of power among the devices that leave the aggregate unchanged, ordered by
      their effect on the grid. They are the leading right singular vectors Psi of J restricted to these redistributions,
      J Q = Phi Sigma Psi'^T, with Psi = Q Psi'.

A latent position p in [-1, 1]^(k+1) says where each channel is: p_0 = w'a (w: share of each device in the total rating) and
p_i = Psi_i' (I - 1 w') a / |Psi_i|_1. The encoder maps the measurements, the set-points of the previous interval and the stored
energy to latent features (state, feasible range and gain of each channel); the policy, shared by all clusters, maps these
features and the context (prices, forecasts, time, stored energy) to target positions; the decoder finds the set-points that
come closest to the targets within the limits of the devices and of the grid, linearized at the measured operating point.

    itf = Interface(cl)                                  # Jacobian, SVD and normalization of a cluster
    z = itf.encode(y, a_prev, E)                         # latent features (T, n_z)
    a, c = itf.decode(target, state, price)              # set-points of the BESSs and curtailment of the PV units (MW)

Adding a cluster needs only its Jacobian and the SVD.
"""
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from JEDI import networks as nw
from JEDI.mpopf import C_CURT
from JEDI.solver import solve_qp

K_MODES = 2                        # grid modes in addition to the aggregate channel
MARGIN = (0.002, 0.01, 0.005)      # decoder: tolerance for the linearization error, voltage (p.u.), branches and PCC (share)
W_MODES = 0.25                     # weight of the grid modes relative to the aggregate in the decoder
REG = 0.05                         # weight of the redistributions outside the k grid modes
PENALTY = 1e4                      # violation of a grid limit in the decoder (per p.u. or share of the rating)
CURTAIL = 2.0                      # weight of the curtailment in the decoder, per MW relative to the total BESS rating
REFINE = 2                         # decoder: linearizations again at the decision if the AC power flow violates a limit


def device_bounds(cl, E, dt=nw.DT):
    """Bounds (..., B) of the BESS powers (MW) within their rating and their energy limits over the next time interval, for the
    stored energy E (..., B) at its start."""
    hi = np.minimum(cl.bess_power, (E - cl.e_min) * cl.eta_d / dt)
    lo = np.maximum(-cl.bess_power, -(cl.e_max - E) / (cl.eta_c * dt))
    return np.minimum(lo, 0), np.maximum(hi, 0)


class Interface:
    """Encoder and decoder of a cluster with k grid modes (default K_MODES). The Jacobian is taken at the no-load operating
    point, so that it depends only on the grid; canonical=False keeps the signs of the singular vectors as computed."""

    def __init__(self, cl, k=K_MODES, canonical=True):
        self.cl, self.k = cl, k
        B = cl.B
        D, G = len(cl.load_bus), cl.G
        pf = nw.power_flow(cl, np.zeros((1, D)), np.zeros((1, D)), pv=np.zeros((1, G)), bess=np.zeros((1, B)))
        S = nw.sensitivities(cl, pf["Vc"], cl.bess_bus)
        V_min, V_max = cl.v_limits
        imp, exp = cl.pcc_limits
        # normalization of the measurements: y = (y_raw - mid) / half
        self.mid = np.r_[np.full(cl.N - 1, (V_max + V_min) / 2), np.zeros(cl.L), (imp - exp) / 2]
        self.half = np.r_[np.full(cl.N - 1, (V_max - V_min) / 2), np.ones(cl.L), (imp + exp) / 2]
        self.n_v, self.n_i = cl.N - 1, cl.L
        dy = np.vstack([S["dV"][0, 1:], S["dI_act"][0], S["dP"][0][None]])        # per MW
        self.J = dy / self.half[:, None] * cl.bess_power[None]                     # (n, B), normalized
        self.w = cl.bess_power / cl.bess_power.sum()
        self.P_r = np.eye(B) - np.outer(np.ones(B), self.w)                        # redistribution part of an action
        Q = sla.null_space(self.w[None]) if B > 1 else np.zeros((1, 0))
        U, s, Vt = np.linalg.svd(self.J @ Q, full_matrices=False)
        k_eff = min(k, Q.shape[1])
        Phi, Psi, sigma = np.zeros((len(self.J), k)), np.zeros((B, k)), np.zeros(k)
        Phi[:, :k_eff], sigma[:k_eff], Psi[:, :k_eff] = U[:, :k_eff], s[:k_eff], Q @ Vt[:k_eff].T
        g0 = self.J @ np.ones(B)                                                   # response to the aggregate
        if canonical:
            for i in range(k_eff):
                ref = Phi[:, i] @ g0
                if abs(ref) < 1e-6 * np.linalg.norm(g0):
                    ref = Psi[np.argmax(np.abs(Psi[:, i])), i]
                if ref < 0:
                    Phi[:, i], Psi[:, i] = -Phi[:, i], -Psi[:, i]
        self.Phi, self.Psi, self.sigma, self.k_eff = Phi, Psi, sigma, k_eff
        self.spectrum = s                                                          # all singular values (redistributions)
        self.g0 = g0
        self.phi0 = g0 / np.linalg.norm(g0)
        l1 = np.abs(Psi).sum(0)
        self.l1 = np.where(l1 > 0, l1, 1.0)
        # positions: p = M a~, with a~ = a / rating
        self.M = np.vstack([self.w, (Psi.T @ self.P_r) / self.l1[:, None]])       # (k + 1, B)
        self.directions = np.c_[np.ones(B), Psi]                                   # device direction of each channel
        self.step = np.r_[1.0, 1 / self.l1]                                        # change of p_i per unit along it
        self.active = np.r_[True, np.arange(k) < k_eff]
        phi_l1 = np.r_[np.abs(self.phi0).sum(), np.abs(Phi).sum(0)]
        self.phi_l1 = np.where(phi_l1 > 0, phi_l1, 1.0)
        # gain: change of the state of each channel per unit change of its position
        self.gain = np.r_[np.linalg.norm(g0) / self.phi_l1[0], sigma * self.l1 / self.phi_l1[1:]]
        self.R = (np.eye(B) - Psi @ Psi.T) @ self.P_r                              # redistributions outside the modes

    # ------------------------------------------------------------------------------------------------------- measurements
    def measure(self, pf):
        """Normalized measurements (T, n) from a power flow result (see networks.power_flow), also of one time interval."""
        V = np.atleast_2d(pf["V"])
        y = np.c_[V[:, 1:], np.atleast_2d(pf["I_act"]), np.reshape(pf["P_pcc"], (len(V), 1))]
        return (y - self.mid) / self.half

    def positions(self, a):
        """Latent positions (..., k + 1) of the set-points a (..., B) in MW."""
        return (a / self.cl.bess_power) @ self.M.T

    def reconstruct(self, p):
        """Set-points (..., B) in MW with the latent positions p and no redistribution outside the k modes (the least-norm
        solution), without limits."""
        return (np.linalg.pinv(self.M) @ p[..., None])[..., 0] * self.cl.bess_power

    # ------------------------------------------------------------------------------------------------------------ encoder
    def encode(self, y, a_prev, E):
        """Latent features (T, 4 (k + 1) + 1) from the normalized measurements y (T, n) at the set-points of the previous time
        interval a_prev (T, B) and the stored energy E (T, B) at the start of the interval. Per channel i: its state (the
        measurements projected on its measurement pattern, averaged), its feasible range [lo, hi] (moving along the channel from
        the previous set-points, within the device limits and the grid limits of the nominal Jacobian) and its gain; then the
        normalized PCC power."""
        cl = self.cl
        x = np.c_[y @ self.phi0, y @ self.Phi] / self.phi_l1
        a_n = a_prev / cl.bess_power
        lo_dev, hi_dev = device_bounds(cl, E)
        lo_dev, hi_dev = lo_dev / cl.bess_power, hi_dev / cl.bess_power
        p_prev = a_n @ self.M.T
        lo, hi = np.zeros_like(p_prev), np.zeros_like(p_prev)
        for i, d in enumerate(self.directions.T):
            if not self.active[i]:
                continue
            s_lo, s_hi = _ray(a_n, d, lo_dev, hi_dev)
            g = self.J @ d                                                         # (n,)
            r_lo, r_hi = _ray(y, g, -1.0, 1.0)
            s_lo, s_hi = np.maximum(s_lo, r_lo), np.minimum(s_hi, r_hi)
            empty = s_lo > s_hi                                                    # no feasible step: a point
            mid = (s_lo + s_hi) / 2
            s_lo, s_hi = np.where(empty, mid, s_lo), np.where(empty, mid, s_hi)
            lo[:, i] = np.clip(p_prev[:, i] + s_lo * self.step[i], -1, 1)
            hi[:, i] = np.clip(p_prev[:, i] + s_hi * self.step[i], -1, 1)
        gain = np.broadcast_to(np.log10(np.maximum(self.gain, 1e-3)), x.shape)
        z = np.stack([x, lo, hi, gain], axis=-1) * self.active[:, None]             # (T, k + 1, 4)
        return np.c_[z.reshape(len(y), -1), y[:, -1]]

    # ------------------------------------------------------------------------------------------------------------ decoder
    def decode(self, target, state, price, latent=True, margin=MARGIN, storage=True, refine=REFINE):
        """Set-points of the BESSs (B,) and curtailment of the PV units (G,) in MW, for the target positions (k + 1,) (latent)
        or the target set-points (B,) in MW (latent=False, for policies in the device space). state: the measured power flow
        at the previous set-points and the available PV (pf, one time interval), the previous set-points p_prev and the stored
        energy E. The grid limits are linearized at the measured operating point; the decision is then checked with the AC
        power flow (from the measured bus injections) and, if it violates a limit, the limits are linearized again at the
        decision and the QP is solved again (at most refine times). The PV units are curtailed at negative prices (below
        -C_CURT) and otherwise only to meet the grid limits. storage=False keeps the BESSs idle (curtailment only)."""
        cl = self.cl
        pf, a_prev = state["pf"], state["p_prev"]
        buses = np.r_[cl.bess_bus, cl.pv_bus].astype(int)
        point = dict(pf=pf, a=a_prev, c=np.zeros(cl.G), sens=nw.sensitivities(cl, pf["Vc"][None], buses))
        S_meas = None
        for it in range(refine + 1):
            a, c = self._solve(target, state, price, latent, margin, storage, point)
            if it == refine:
                break
            if S_meas is None:                                                     # measured bus injections (p.u.)
                S_meas = pf["Vc"] * np.conj(cl.Y @ pf["Vc"])
            S = S_meas.copy()
            np.add.at(S, cl.bess_bus, (a - a_prev) / cl.base_mva)
            np.add.at(S, cl.pv_bus, -c / cl.base_mva)
            try:
                V = nw.solve_power_flow(cl, S[None], V0=pf["Vc"][None])
            except RuntimeError:
                break
            new = {key: v[0] for key, v in nw.flows(cl, V).items()}
            if not self._violated(new):
                break
            point = dict(pf=new, a=a, c=c, sens=nw.sensitivities(cl, V, buses))
        return a, c

    def _violated(self, pf):
        """Whether the power flow pf (one time interval) violates a grid limit."""
        V_min, V_max = self.cl.v_limits
        imp, exp = self.cl.pcc_limits
        V = pf["V"][1:]
        return bool((V > V_max).any() or (V < V_min).any() or (pf["I"] > 1).any() or pf["P_pcc"] > imp or -pf["P_pcc"] > exp)

    def _solve(self, target, state, price, latent, margin, storage, point):
        """The QP of the decoder with the grid limits linearized at point (power flow pf, set-points a and curtailment c in MW,
        sensitivities sens)."""
        cl = self.cl
        B, G = cl.B, cl.G
        a_prev, E = state["p_prev"], state["E"]
        pf, sens = point["pf"], point["sens"]
        lo_a, hi_a = device_bounds(cl, E)
        if not storage:
            lo_a, hi_a = np.zeros(B), np.zeros(B)
        avail = np.maximum(state["pv_avail"], 0)
        rating_pv = np.maximum(cl.pv_rating, 1e-9)
        n = B + G + 4
        # objective, in a~ = a / rating, c~ = c / rating_pv and the slack of each group
        P = np.zeros((n, n))
        q = np.zeros(n)
        if latent:
            W = np.diag(np.r_[1.0, np.full(self.k, W_MODES)] * self.active)
            P[:B, :B] = self.M.T @ W @ self.M + REG * self.R.T @ self.R
            q[:B] = -self.M.T @ W @ np.clip(target, -1, 1)
        else:
            P[:B, :B] = np.eye(B) / B
            q[:B] = -np.clip(target / cl.bess_power, -1, 1) / B
        P[:B, :B] += 1e-6 * np.eye(B)
        P[B:B + G, B:B + G] = 1e-6 * np.eye(G)
        share = rating_pv / cl.bess_power.sum()
        q[B:B + G] = (-CURTAIL if price < -C_CURT else CURTAIL) * share
        q[B + G:] = PENALTY
        # constraints
        rows, lo, hi = [sp.eye(n, format="csr")], [np.r_[lo_a / cl.bess_power, np.zeros(G), np.zeros(4)]], \
            [np.r_[hi_a / cl.bess_power, avail / rating_pv, np.full(4, np.inf)]]
        V_min, V_max = cl.v_limits
        dV, dI, dP = sens["dV"][0, 1:], sens["dI"][0], sens["dP"][0][None]
        imp, exp = cl.pcc_limits
        groups = [(dV, pf["V"][1:], V_max - margin[0], 0), (-dV, -pf["V"][1:], -(V_min + margin[0]), 1),
                  (dI, pf["I"], 1 - margin[1], 2), (dP / imp, np.r_[pf["P_pcc"] / imp], 1 - margin[2], 3),
                  (-dP / exp, np.r_[-pf["P_pcc"] / exp], 1 - margin[2], 3)]
        a0, c0 = point["a"] / cl.bess_power, point["c"] / rating_pv                  # linearization point
        for s, y0, limit, slack in groups:
            cb, cg = s[:, :B] * cl.bess_power, -s[:, B:] * rating_pv                     # per unit of a~ and c~
            base = y0 - cb @ a0 - cg @ c0
            reach = base + np.maximum(cb * (lo_a / cl.bess_power), cb * (hi_a / cl.bess_power)).sum(1) \
                + np.maximum(cg * (avail / rating_pv), 0).sum(1)
            keep = reach > limit - 1e-9
            if not keep.any():
                continue
            m = int(keep.sum())
            A = np.zeros((m, n))
            A[:, :B], A[:, B:B + G], A[:, B + G + slack] = cb[keep], cg[keep], -1.0
            rows.append(sp.csr_matrix(A))
            lo.append(np.full(m, -np.inf))
            hi.append(limit - base[keep])
        x = solve_qp(P, q, sp.vstack(rows, format="csr"), np.concatenate(lo), np.concatenate(hi))
        if x is None:                                                                   # keep the previous set-points
            x = np.r_[np.clip(a_prev / cl.bess_power, lo_a / cl.bess_power, hi_a / cl.bess_power), np.zeros(G + 4)]
        a = np.clip(x[:B] * cl.bess_power, lo_a, hi_a)
        c = np.clip(x[B:B + G] * rating_pv, 0, avail)
        return a, c


def _ray(x0, d, lo, hi):
    """Range [s_lo, s_hi] (T,) of the steps s with lo <= x0 + s d <= hi elementwise; x0 (T, n), d (n,). A row that is already
    outside its limits allows only the steps that do not take it further out."""
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(d > 1e-12, (hi - x0) / d, np.where(d < -1e-12, (lo - x0) / d, np.inf))
        down = np.where(d > 1e-12, (lo - x0) / d, np.where(d < -1e-12, (hi - x0) / d, -np.inf))
    up = np.where(np.isnan(up), np.inf, up)
    down = np.where(np.isnan(down), -np.inf, down)
    return down.max(1), up.min(1)
