"""Evaluation of the set-points of a cluster over one day with the AC power flow and the exact battery model, and the closed-loop
simulation of an online controller.

    result = evaluate(cl, profiles, p, c, E_init)          # cost and limits of given set-points (T, B) and (T, G)
    result = simulate(cl, profiles, E_init, controller)    # set-points chosen online, one time interval after the other

The cost of a day is the cost of the energy exchanged at the PCC at the day-ahead price, plus the degradation of the BESSs and the
curtailment, minus the value of the stored energy that is gained over the day (mean price of the day).
"""
import time

import numpy as np

from JEDI import networks as nw
from JEDI.mpopf import C_CURT, C_DEG, terminal_value

TOL_V, TOL_I = 1e-4, 1e-3          # p.u. and share of the rating (branches and PCC): violations below these are numerical noise


def evaluate(cl, profiles, p, c, E_init, pf=None):
    """Cost and grid state of the set-points p (T, B) and c (T, G) over one day."""
    dt, price = nw.DT, profiles["price"]
    load_p, load_q = cl.loads(profiles["load"])
    pv_avail = cl.pv_available(profiles["pv"])
    c = np.clip(c, 0, pv_avail)
    if pf is None:
        pf = nw.power_flow(cl, load_p, load_q, pv=pv_avail - c, bess=p)
    E = nw.battery_energy(p.T, E_init, cl.eta_c, cl.eta_d).T                    # (T, B), exact
    V_min, V_max = cl.v_limits
    V = pf["V"][:, 1:]
    over_v = np.clip(V - V_max, 0, None).max(axis=1)
    under_v = np.clip(V_min - V, 0, None).max(axis=1)
    over_i = np.clip(pf["I"] - 1, 0, None).max(axis=1)
    imp, exp = cl.pcc_limits
    over_p = np.clip(np.maximum(pf["P_pcc"] / imp, -pf["P_pcc"] / exp) - 1, 0, None)
    energy = dt * price @ pf["P_pcc"]
    degradation = dt * C_DEG * np.abs(p).sum()
    curtailment = dt * C_CURT * c.sum()
    stored = terminal_value(price) * (E[-1] - E_init).sum()
    return dict(cost=energy + degradation + curtailment - stored, energy=energy, degradation=degradation,
                curtailment_cost=curtailment, stored_value=stored, curtailed=dt * c.sum(), throughput=dt * np.abs(p).sum(),
                V=pf["V"], I=pf["I"], P_pcc=pf["P_pcc"], E=E, p=p, c=c, losses=dt * pf["losses"].sum(),
                over_v=over_v, under_v=under_v, over_i=over_i, over_p=over_p,
                violations=int(((over_v > TOL_V) | (under_v > TOL_V) | (over_i > TOL_I) | (over_p > TOL_I)).sum()),
                violations_v=int(((over_v > TOL_V) | (under_v > TOL_V)).sum()), violations_i=int((over_i > TOL_I).sum()),
                violations_p=int((over_p > TOL_I).sum()),
                max_violation_v=float(max(over_v.max(), under_v.max())), max_overload=float(over_i.max()),
                max_pcc_violation=float(over_p.max()),
                soc_violation=float(max(np.max(cl.e_min - E, initial=0), np.max(E - cl.e_max, initial=0))))


def simulate(cl, profiles, E_init, controller):
    """Closed loop over one day. In each time interval k, the controller receives the state (time interval, stored energy at its
    start, set-points of the previous interval, the AC power flow at these set-points with the loads and PV of interval k, and
    the available PV power) and returns the set-points (p, c) of interval k. Returns evaluate(...) and the computation time per decision (s)."""
    load_p, load_q = cl.loads(profiles["load"])
    pv_avail = cl.pv_available(profiles["pv"])
    T = len(profiles["price"])
    p, c = np.zeros((T, cl.B)), np.zeros((T, cl.G))
    E = E_init.copy()
    p_prev = np.zeros(cl.B)
    V0, times = None, []
    controller.reset(cl, profiles, E_init)
    for k in range(T):
        pf = nw.power_flow(cl, load_p[[k]], load_q[[k]], pv=pv_avail[[k]], bess=p_prev[None], V0=V0)
        V0 = pf["Vc"]
        state = dict(k=k, E=E.copy(), p_prev=p_prev.copy(), pf={key: v[0] for key, v in pf.items()}, pv_avail=pv_avail[k])
        start = time.perf_counter()
        p[k], c[k] = controller.act(state)
        times.append(time.perf_counter() - start)
        p[k] = np.clip(p[k], -cl.bess_power, cl.bess_power)
        c[k] = np.clip(c[k], 0, pv_avail[k])
        E = nw.battery_energy(p[[k]].T, E, cl.eta_c, cl.eta_d)[:, 0]
        p_prev = p[k]
    result = evaluate(cl, profiles, p, c, E_init)
    result["time"] = np.array(times)
    return result
