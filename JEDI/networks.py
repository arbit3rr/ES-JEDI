"""Grid clusters, profiles and the AC power flow.

1. Profiles: real data of the Netherlands in 2026 (data/profiles.csv): load, PV, day-ahead prices and the forecasts.
2. Cluster model: a distribution grid from pandapower with its loads and flexible devices (BESSs and PV units), connected to the
   upstream grid at its slack bus, the point of common coupling (PCC).
3. Power flow: Newton-Raphson in polar coordinates, vectorized over time, and the sensitivities of the bus voltages, the branch
   currents and the PCC power to the device injections, from the power flow Jacobian.
4. Test clusters: nine standard distribution grids, five for training and four unseen ones (see CLUSTERS), each with a
   transport capacity at its PCC for import and export (a congested upstream grid, as in flexible connection agreements).

       clusters = build_clusters()      # dict name -> Cluster

Injections are positive, all powers in MW (Mvar), voltages in p.u., branch currents relative to their rating. T time intervals,
N buses (bus 0 is the slack bus), L branches, B BESSs, G PV units, D loads.
"""
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import pandapower as pp
    import pandapower.networks as pn
    from pandapower.pypower.makeYbus import makeYbus
    from pandapower.pypower.idx_brch import BR_STATUS, F_BUS, T_BUS
    from pandapower.pypower.idx_bus import BUS_TYPE, REF, BASE_KV

# ------------------------------------------------------------------------------------------------------------- profiles
DT = 0.25                                # h
T = 96                                   # time intervals per day
HOURS = DT * np.arange(T)                # start of each time interval (h)
PROFILES = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "profiles.csv")
ALL_DAYS = list(PROFILES.date.unique())
DAYS = ALL_DAYS[1:]                      # the PV forecast is the PV of the previous day
TEST_DAYS = DAYS[4::5]                   # every fifth day
BIAS_DAYS = 7                            # days for the correction of the load forecast
TRAIN_DAYS = [d for d in DAYS if d not in TEST_DAYS]


def day_profiles(day):
    """Profiles of one day (T,): load and its day-ahead forecast (share of the annual peak), PV and its forecast, the PV of the
    previous day (share of the annual peak) and the day-ahead price (EUR/MWh). The published load forecast is biased; the corrected
    one adds its mean error over the previous BIAS_DAYS days at the same time of day."""
    i = ALL_DAYS.index(day)
    x = PROFILES[PROFILES.date == day]
    previous = PROFILES[PROFILES.date == ALL_DAYS[i - 1]]
    assert len(x) == T and len(previous) == T, day
    recent = PROFILES[PROFILES.date.isin(ALL_DAYS[max(0, i - BIAS_DAYS):i])]
    error = (recent.load - recent.load_forecast).to_numpy().reshape(-1, T).mean(0)
    return dict(load=x.load.to_numpy(), load_forecast=x.load_forecast.to_numpy(), pv=x.pv.to_numpy(),
                load_forecast_corrected=x.load_forecast.to_numpy() + error,
                pv_forecast=previous.pv.to_numpy(), price=x.price.to_numpy())


# -------------------------------------------------------------------------------------------------------- cluster model
@dataclass
class Cluster:
    """Distribution grid with its loads and flexible devices."""
    name: str
    kind: str                    # MV or LV
    topology: str                # radial or meshed
    role: str                    # training or unseen
    base_mva: float
    Y: np.ndarray                # (N, N) bus admittance matrix (p.u.)
    Yf: np.ndarray               # (L, N) branch admittance at the from bus
    f: np.ndarray                # (L,) from bus
    t: np.ndarray                # (L,) to bus
    rating: np.ndarray           # (L,) branch rating (p.u. current)
    is_trafo: np.ndarray         # (L,)
    v_slack: float
    v_limits: tuple              # (V_min, V_max) of all buses except the slack bus
    load_bus: np.ndarray         # (D,)
    load_p: np.ndarray           # (D,) peak load (MW)
    load_q: np.ndarray           # (D,) (Mvar) at the peak load
    pv_bus: np.ndarray           # (G,)
    pv_rating: np.ndarray        # (G,) MW
    bess_bus: np.ndarray         # (B,)
    bess_power: np.ndarray       # (B,) MW
    bess_energy: np.ndarray      # (B,) MWh
    eta_c: float = 0.95
    eta_d: float = 0.95
    soc_limits: tuple = (0.1, 0.9)
    pcc_limits: tuple = (np.inf, np.inf)    # (import, export) MW: transport capacity of the cluster at the PCC
    bus_names: list = field(default_factory=list)
    vn_kv: np.ndarray = None     # (N,) nominal voltage
    pp_bus: np.ndarray = None    # (N,) pandapower bus index of each bus

    @property
    def N(self):
        return len(self.Y)

    @property
    def L(self):
        return len(self.f)

    @property
    def B(self):
        return len(self.bess_bus)

    @property
    def G(self):
        return len(self.pv_bus)

    @property
    def e_min(self):
        return self.soc_limits[0] * self.bess_energy

    @property
    def e_max(self):
        return self.soc_limits[1] * self.bess_energy

    def loads(self, profile):
        """Loads (T, D) in MW and Mvar for a load profile (T,), share of the annual peak."""
        return np.outer(profile, self.load_p), np.outer(profile, self.load_q)

    def pv_available(self, profile):
        """Available PV power (T, G) in MW for a PV profile (T,)."""
        return np.outer(profile, self.pv_rating)


def from_pandapower(net, name, kind, topology, role, v_slack, v_limits, pv, bess, load_scale=1.0, ratings=None):
    """Cluster from a pandapower network. pv: (pandapower bus, MW) per PV unit; bess: (pandapower bus, MW, MWh) per BESS;
    load_scale scales all loads; ratings (MVA, optional) replaces the line ratings, e.g. of test cases without ratings.
    A line with an open switch is out of service, so that pandapower adds no auxiliary bus for it. The phase shift of the
    transformers is neglected, which does not change the power flow of grids with a single transformer level."""
    net = net.deepcopy()
    open_lines = net.switch[(net.switch.et == "l") & ~net.switch.closed].element.unique()
    net.line.loc[open_lines, "in_service"] = False
    net.trafo["shift_degree"] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp.runpp(net)
    ppc, lookup = net._ppc, net._pd2ppc_lookups
    base = float(ppc["baseMVA"])
    bus, branch = ppc["bus"], ppc["branch"]
    slack = int(np.where(bus[:, BUS_TYPE] == REF)[0][0])
    connected = [b for b in range(len(bus)) if bus[b, BUS_TYPE] != 4 and b != slack]     # type 4: isolated
    order = [slack] + connected
    position = np.full(len(bus), -1)
    position[order] = np.arange(len(order))
    Ybus, Yf, _ = makeYbus(base, bus, branch)
    Ybus, Yf = Ybus.toarray()[np.ix_(order, order)], Yf.toarray()[:, order]

    # branches in service: lines, then transformers (pandapower order), with their ratings
    rows, rating, is_trafo = [], [], []
    vn = bus[:, BASE_KV]
    start, _ = lookup["branch"]["line"]
    for i, (idx, line) in enumerate(net.line.iterrows()):
        r = start + i
        if branch[r, BR_STATUS].real > 0:
            i_ka = line.max_i_ka * line.parallel * line.df
            mva = ratings[idx] if ratings is not None else np.sqrt(3) * vn[int(branch[r, F_BUS].real)] * i_ka
            rows.append(r), rating.append(mva / base), is_trafo.append(False)
    if "trafo" in lookup["branch"]:
        start, _ = lookup["branch"]["trafo"]
        for i, (_, tr) in enumerate(net.trafo.iterrows()):
            r = start + i
            if branch[r, BR_STATUS].real > 0:
                rows.append(r), rating.append(tr.sn_mva / base), is_trafo.append(True)
    rows = np.array(rows)
    f = position[branch[rows, F_BUS].real.astype(int)]
    t = position[branch[rows, T_BUS].real.astype(int)]

    ppc_of = lambda b: position[int(lookup["bus"][b])]         # pandapower bus -> bus of the cluster
    loads = net.load[net.load.in_service]
    inverse = {}
    for b in net.bus.index:                                     # first pandapower bus of each bus of the cluster
        if position[int(lookup["bus"][b])] >= 0:
            inverse.setdefault(position[int(lookup["bus"][b])], b)
    assert len(inverse) == len(order) and (loads.bus.map(ppc_of) >= 0).all()
    return Cluster(name=name, kind=kind, topology=topology, role=role, base_mva=base, Y=Ybus, Yf=Yf[rows], f=f, t=t,
                   rating=np.array(rating), is_trafo=np.array(is_trafo), v_slack=v_slack, v_limits=v_limits,
                   load_bus=np.array([ppc_of(b) for b in loads.bus]), load_p=load_scale * loads.p_mw.to_numpy(),
                   load_q=load_scale * loads.q_mvar.to_numpy(),
                   pv_bus=np.array([ppc_of(b) for b, _ in pv], int), pv_rating=np.array([r for _, r in pv], float),
                   bess_bus=np.array([ppc_of(b) for b, *_ in bess], int),
                   bess_power=np.array([p for _, p, _ in bess], float), bess_energy=np.array([e for *_, e in bess], float),
                   bus_names=[str(net.bus.name[inverse[n]]) for n in range(len(order))], vn_kv=vn[order],
                   pp_bus=np.array([inverse[n] for n in range(len(order))]))


# ------------------------------------------------------------------------------------------------------------ power flow
def injections(cl, load_p, load_q, pv=None, bess=None):
    """Complex bus injections (T, N) in p.u. for loads (T, D), PV injections (T, G) and BESS injections (T, B) in MW."""
    Tn = load_p.shape[0]
    S = np.zeros((Tn, cl.N), complex)
    np.add.at(S.T, cl.load_bus, -(load_p + 1j * load_q).T)
    if pv is not None and cl.G:
        np.add.at(S.T, cl.pv_bus, pv.T)
    if bess is not None and cl.B:
        np.add.at(S.T, cl.bess_bus, bess.T)
    return S / cl.base_mva


def _derivatives(Y, V):
    """dS/dVa and dS/dVm of the bus injections (T, N, N), as in MATPOWER's dSbus_dV."""
    I = V @ Y.T
    Vn = V / np.abs(V)
    diag = np.arange(len(Y))
    dVm = V[:, :, None] * np.conj(Y[None] * Vn[:, None, :])
    dVm[:, diag, diag] += np.conj(I) * Vn
    dVa = -1j * V[:, :, None] * np.conj(Y[None] * V[:, None, :])
    dVa[:, diag, diag] += 1j * V * np.conj(I)
    return dVa, dVm, I


def _jacobian(Y, V):
    """Power flow Jacobian (T, 2(N-1), 2(N-1)) for the angles and magnitudes of all buses except the slack bus."""
    dVa, dVm, I = _derivatives(Y, V)
    a, m = dVa[:, 1:, 1:], dVm[:, 1:, 1:]
    return np.block([[a.real, m.real], [a.imag, m.imag]]), I


def solve_power_flow(cl, S, V0=None, tol=1e-9, max_iter=30):
    """Newton-Raphson for the injections S (T, N) in p.u.; returns the complex voltages (T, N)."""
    n = cl.N - 1
    V = np.full(S.shape, cl.v_slack + 0j) if V0 is None else V0.copy()
    V[:, 0] = cl.v_slack
    for _ in range(max_iter):
        I = V @ cl.Y.T
        mismatch = (V * np.conj(I) - S)[:, 1:]
        F = np.concatenate([mismatch.real, mismatch.imag], axis=1)
        if np.abs(F).max() < tol:
            return V
        J, _ = _jacobian(cl.Y, V)
        dx = np.linalg.solve(J, -F[:, :, None])[:, :, 0]
        Va, Vm = np.angle(V[:, 1:]) + dx[:, :n], np.abs(V[:, 1:]) + dx[:, n:]
        V[:, 1:] = Vm * np.exp(1j * Va)
    raise RuntimeError(f"power flow of {cl.name} did not converge")


def power_flow(cl, load_p, load_q, pv=None, bess=None, V0=None):
    """AC power flow for loads (T, D), PV injections (T, G) and BESS injections (T, B) in MW.

    Returns the complex voltages Vc and their magnitudes V (T, N), the branch currents I relative to their ratings (T, L), the
    signed active current I_act at the from bus relative to the rating (T, L), the PCC power P_pcc (import > 0, MW) and the losses
    (MW), each (T,)."""
    S = injections(cl, load_p, load_q, pv, bess)
    out = flows(cl, solve_power_flow(cl, S, V0))
    out["losses"] = out["P_pcc"] + S.real[:, 1:].sum(axis=1) * cl.base_mva
    return out


def flows(cl, V):
    """Voltage magnitudes, branch currents and PCC power at the complex voltages V (T, N), as in power_flow (without the
    losses)."""
    If = V @ cl.Yf.T
    Sf = V[:, cl.f] * np.conj(If)
    S0 = V[:, 0] * np.conj(V @ cl.Y[0])
    return dict(Vc=V, V=np.abs(V), I=np.abs(If) / cl.rating, I_act=Sf.real / np.abs(V[:, cl.f]) / cl.rating,
                P_pcc=S0.real * cl.base_mva)


def sensitivities(cl, Vc, buses):
    """Sensitivities to an active injection of 1 MW at each bus in `buses` (C,), at the operating points Vc (T, N).

    Returns dV (T, N, C) in p.u./MW, dI and dI_act (T, L, C) of the branch current magnitude and of the signed active current,
    relative to the rating per MW, and dP (T, C), the change of the PCC power (MW/MW)."""
    n, C = cl.N - 1, len(buses)
    J, I = _jacobian(cl.Y, Vc)
    rhs = np.zeros((2 * n, C))
    rhs[np.asarray(buses) - 1, np.arange(C)] = 1.0 / cl.base_mva
    dx = np.linalg.solve(J, np.broadcast_to(rhs, (len(Vc), 2 * n, C)))
    Vm = np.abs(Vc)
    dVa = np.concatenate([np.zeros((len(Vc), 1, C)), dx[:, :n]], axis=1)
    dVm = np.concatenate([np.zeros((len(Vc), 1, C)), dx[:, n:]], axis=1)
    dVc = Vc[:, :, None] * (dVm / Vm[:, :, None] + 1j * dVa)                   # (T, N, C)
    If = Vc @ cl.Yf.T                                                          # (T, L)
    dIf = np.einsum("ln,tnc->tlc", cl.Yf, dVc)
    dI = (np.conj(If)[:, :, None] * dIf).real / np.maximum(np.abs(If), 1e-9)[:, :, None] / cl.rating[:, None]
    Vf, dVf, dVmf = Vc[:, cl.f], dVc[:, cl.f], dVm[:, cl.f]
    Pf = (Vf * np.conj(If)).real
    dPf = (dVf * np.conj(If)[:, :, None] + Vf[:, :, None] * np.conj(dIf)).real
    dI_act = (dPf / np.abs(Vf)[:, :, None] - Pf[:, :, None] * dVmf / np.abs(Vf)[:, :, None] ** 2) / cl.rating[:, None]
    dP = (Vc[:, :1] * np.conj(np.einsum("n,tnc->tc", cl.Y[0], dVc))).real * cl.base_mva
    return dict(dV=dVm, dI=dI, dI_act=dI_act, dP=dP)


def battery_energy(p, E_init, eta_c, eta_d, dt=DT):
    """Exact stored energy (..., T) at the end of each time interval for the BESS injection p (..., T), discharge > 0."""
    flow = np.where(p > 0, p / eta_d, p * eta_c)
    return E_init[..., None] - dt * np.cumsum(flow, axis=-1)


# --------------------------------------------------------------------------------------------------------- test clusters
# All BESSs store energy for 2 h at their rated power, between 10 and 90 % of their capacity, with an efficiency of 0.95 for
# charging and for discharging. The PV units follow the PV profile and all loads the load profile, each scaled to its rating.
BESS_HOURS = 2.0
MV_LIMITS, LV_LIMITS = (0.95, 1.05), (0.90, 1.10)
EXPORT_CAP = 0.5      # transport capacity at the PCC for export: half the annual peak export without control
IMPORT_ENERGY = 0.3    # and for import: the lowest capacity at which, on each day, the BESSs can supply the energy above it from
                       # 30 % of their capacity, at no more than half their power (feasible from half-full BESSs)


def _cigre_mv(meshed):
    """CIGRE MV benchmark without the lumped loads at buses 1 and 12, which stand for further feeders; meshed closes the
    three switches S1-S3. PV at the buses with more than 100 kW of load, rated at twice the load; BESSs at buses 5, 10 and 14."""
    net = pn.create_cigre_network_mv(with_der=False)
    net.load = net.load[~net.load.bus.isin([1, 12])]
    if meshed:
        net.switch["closed"] = True
    loads = net.load.groupby("bus").p_mw.sum()
    pv = [(int(b), round(2.0 * p, 3)) for b, p in loads.items() if p > 0.1]
    bess = [(b, 1.0, BESS_HOURS) for b in (5, 10, 14)]
    return dict(net=net, pv=pv, bess=bess, v_slack=1.02, v_limits=MV_LIMITS)


def _ieee33(meshed):
    """IEEE 33-bus system (Baran and Wu); meshed closes the five tie lines. The test case defines no ratings: the main feeder is
    rated at 4 MVA (5 MVA near the substation) and the laterals at 1.5 MVA. PV at eight buses, rated at 1.5 times the total load;
    BESSs at the ends of the three longest feeders (buses 18, 25 and 33)."""
    net = pn.case33bw()
    if meshed:
        net.line["in_service"] = True
    ratings = pd.Series(np.where(net.line.index < 20, 4.0, 1.5), index=net.line.index)
    ratings[net.line.from_bus.isin([0, 1, 2]) & (net.line.index < 20)] = 5.0
    pv_buses = [5, 9, 13, 16, 20, 23, 27, 30]
    pv = [(b, round(1.5 * net.load.p_mw.sum() / len(pv_buses), 3)) for b in pv_buses]
    bess = [(b, 0.4, 0.4 * BESS_HOURS) for b in (17, 24, 32)]
    return dict(net=net, pv=pv, bess=bess, v_slack=1.03, v_limits=MV_LIMITS, ratings=ratings)


def _oberrhein(sub, n_bess, v_slack):
    """One of the two substations of the MV Oberrhein grid, with the loads scaled by 0.6 as in pandapower. The PV units of the
    grid are rated at 2.5 times their capacity in the test case; n_bess BESSs of 2 MW at the buses with the lowest voltage at the
    peak load, one per voltage level (at least 2 mV apart)."""
    net = pn.mv_oberrhein(separation_by_sub=True)[sub]
    pv = [(int(s.bus), round(2.5 * s.p_mw, 4)) for _, s in net.sgen.iterrows()]
    cl = from_pandapower(net, "", "", "", "", v_slack, MV_LIMITS, [], [], 0.6)
    V = power_flow(cl, *cl.loads(np.ones(1)))["V"][0]
    chosen = []
    for n in np.argsort(V):
        if len(chosen) < n_bess and all(abs(V[n] - V[c]) > 0.002 for c in chosen):
            chosen.append(n)
    bess = [(int(cl.pp_bus[n]), 2.0, 2.0 * BESS_HOURS) for n in chosen]
    return dict(net=net, pv=pv, bess=bess, v_slack=v_slack, v_limits=MV_LIMITS, load_scale=0.6)


def _lv(net, pv_kw, bess_every, v_slack, load_scale, pv_every=1):
    """LV grid with PV of pv_kw at every pv_every-th house (all by default) and a home battery of 5 kW and 10 kWh at every
    bess_every-th house, starting with the second one."""
    houses = list(net.load.bus)
    pv = [(int(b), pv_kw / 1000) for i, b in enumerate(houses) if pv_every == 1 or i % pv_every != 0]
    bess = [(int(b), 0.005, 0.005 * BESS_HOURS) for i, b in enumerate(houses) if i % bess_every == 1]
    return dict(net=net, pv=pv, bess=bess, v_slack=v_slack, v_limits=LV_LIMITS, load_scale=load_scale)


# name: (kind, topology, role, definition)
CLUSTERS = {
    "CIGRE MV": ("MV", "radial", "training", lambda: _cigre_mv(False)),
    "IEEE 33": ("MV", "radial", "training", lambda: _ieee33(False)),
    "Oberrhein A": ("MV", "radial", "training", lambda: _oberrhein(0, 4, 0.99)),
    "Kerber rural": ("LV", "radial", "training", lambda: _lv(pn.kb_extrem_landnetz_kabel(), 10, 3, 1.04, 0.5)),
    "Village": ("LV", "radial", "training",
                lambda: _lv(pn.create_synthetic_voltage_control_lv_network("village_1"), 8, 4, 1.03, 1.0, pv_every=3)),
    "Oberrhein B": ("MV", "radial", "unseen", lambda: _oberrhein(1, 5, 0.985)),
    "IEEE 33 meshed": ("MV", "meshed", "unseen", lambda: _ieee33(True)),
    "CIGRE MV meshed": ("MV", "meshed", "unseen", lambda: _cigre_mv(True)),
    "Kerber village": ("LV", "radial", "unseen", lambda: _lv(pn.kb_extrem_dorfnetz(), 10, 3, 1.04, 0.5)),
}
TRAINING = [n for n, c in CLUSTERS.items() if c[2] == "training"]
UNSEEN = [n for n, c in CLUSTERS.items() if c[2] == "unseen"]


def build_cluster(name):
    """Cluster of the test case by name (see CLUSTERS)."""
    kind, topology, role, definition = CLUSTERS[name]
    d = definition()
    cl = from_pandapower(d["net"], name, kind, topology, role, d["v_slack"], d["v_limits"], d["pv"], d["bess"],
                         d.get("load_scale", 1.0), d.get("ratings"))
    days = PROFILES[PROFILES.date.isin(DAYS)]
    net_load = days.load.to_numpy() * cl.load_p.sum() - days.pv.to_numpy() * cl.pv_rating.sum()
    cl.pcc_limits = (_import_capacity(net_load.reshape(-1, T), cl), round(EXPORT_CAP * -net_load.min(), 4))
    return cl


def _import_capacity(net_load, cl):
    """Import capacity (MW) for the daily net loads (days, T) without control, see IMPORT_ENERGY."""
    lo, hi = 0.0, net_load.max()
    for _ in range(50):
        cap = (lo + hi) / 2
        excess = np.clip(net_load - cap, 0, None)
        ok = (DT * excess.sum(1)).max() <= IMPORT_ENERGY * cl.bess_energy.sum() and excess.max() <= 0.5 * cl.bess_power.sum()
        lo, hi = (lo, cap) if ok else (cap, hi)
    return round(hi, 4)


def build_clusters(names=None):
    """All clusters of the test case (or those in names), as a dict name -> Cluster."""
    return {n: build_cluster(n) for n in (names or CLUSTERS)}
