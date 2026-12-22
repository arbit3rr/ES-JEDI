"""Methods to compare with JEDI, as controllers for simulation.simulate (reset(cl, profiles, E_init) and act(state)).

References
    Uncontrolled    BESSs idle, no curtailment.
    NoStorage       BESSs idle, PV curtailed at negative prices and to meet the grid limits (the reference for the savings).
Optimization
    Myopic          the OPF of the current time interval, with the stored energy valued at the mean price of the day.
    MPC             the MPOPF over the rest of the day with the forecasts of the load and PV, re-solved in each interval. The
                    set-points of both pass the decoder of JEDI, as a safety filter like in the methods below.
    EDFilter        economic dispatch of the BESSs with the day-ahead prices but without the grid (an LP of one aggregate
                    BESS), re-solved in each interval, with the decoder of JEDI as a safety filter that enforces the grid limits.
Learning (imitation of the same teacher, with the decoder of JEDI in the space of the devices as a safety filter)
    LocalMLP        an MLP for one cluster, trained on the data of that cluster (it cannot be applied to another cluster).
    GNN             a graph neural network on the buses of the grid, trained on the training clusters and applied zero-shot.
"""
import numpy as np
import torch
from torch import nn

from JEDI import networks as nw
from JEDI.dataset import LOGS, cluster, run_parallel, teacher
from JEDI.interface import K_MODES, Interface, device_bounds
from JEDI.mpopf import aggregate_dispatch, slp, terminal_value
from JEDI.policy import BETA, DEVICE, EPOCHS, MLP, N_PLAN, SLACK_TOL, context, fit, predict


# ----------------------------------------------------------------------------------------------------------- references
class Uncontrolled:
    def reset(self, cl, profiles, E_init):
        self.cl = cl

    def act(self, state):
        return np.zeros(self.cl.B), np.zeros(self.cl.G)


class NoStorage:
    def reset(self, cl, profiles, E_init):
        self.itf, self.price = Interface(cl), profiles["price"]

    def act(self, state):
        return self.itf.decode(np.zeros(self.itf.cl.B), state, self.price[state["k"]], latent=False, storage=False)


# --------------------------------------------------------------------------------------------------------- optimization
def _horizon(cl, profiles, k, forecast):
    """Loads and available PV over the time intervals k.. (measured now, forecast or actual afterwards)."""
    load = (profiles["load_forecast_corrected"] if forecast else profiles["load"])[k:].copy()
    pv = (profiles["pv_forecast"] if forecast else profiles["pv"])[k:].copy()
    load[0], pv[0] = profiles["load"][k], profiles["pv"][k]
    return (*cl.loads(load), cl.pv_available(pv))


class Myopic:
    """OPF of the current time interval (SLP), the stored energy valued at the mean price of the day."""

    def reset(self, cl, profiles, E_init):
        self.cl, self.profiles, self.itf = cl, profiles, Interface(cl)
        self.value = terminal_value(profiles["price"])

    def act(self, state):
        k = state["k"]
        load_p, load_q, pv = _horizon(self.cl, self.profiles, k, False)
        sol = slp(self.cl, load_p[:1], load_q[:1], pv[:1], self.profiles["price"][k:k + 1], state["E"], self.value,
                  max_iter=3, final_pf=False)
        return self.itf.decode(sol["p"][0], state, self.profiles["price"][k], latent=False)


class MPC:
    """MPOPF over the rest of the day, solved in each time interval by one SLP iteration from the plan of the previous interval. It
    uses the PV of the previous day and the load forecast corrected for its bias, which the learned methods learn from the data
    instead (perfect=True: the actual profiles)."""

    def __init__(self, perfect=False, iterations=1):
        self.forecast, self.iterations, self.failures = not perfect, iterations, 0

    def reset(self, cl, profiles, E_init):
        self.cl, self.profiles, self.plan, self.itf = cl, profiles, None, Interface(cl)
        self.value = terminal_value(profiles["price"])

    def act(self, state):
        k, cl = state["k"], self.cl
        load_p, load_q, pv = _horizon(cl, self.profiles, k, self.forecast)
        price = self.profiles["price"][k:]
        if self.plan is None:
            sol = slp(cl, load_p, load_q, pv, price, state["E"], self.value, final_pf=False)
        else:
            p0, c0 = self.plan[0][1:], np.minimum(self.plan[1][1:], pv)
            try:
                sol = slp(cl, load_p, load_q, pv, price, state["E"], self.value, p0=p0, c0=c0, max_iter=self.iterations,
                          rho0=1.0, final_pf=False)
            except RuntimeError:                                                 # LP not solved: keep the previous plan
                sol = dict(p=p0, c=c0)
                self.failures += 1
        self.plan = (sol["p"], sol["c"])
        return self.itf.decode(sol["p"][0], state, price[0], latent=False)


class EDFilter:
    """Economic dispatch with the day-ahead prices (no grid, no forecasts), each BESS at the share of its rating of the
    aggregate, with the decoder as a safety filter."""

    def reset(self, cl, profiles, E_init):
        self.cl, self.price, self.itf = cl, profiles["price"], Interface(cl)
        self.value = terminal_value(self.price)

    def act(self, state):
        k = state["k"]
        u = aggregate_dispatch(self.cl, self.price[k:], state["E"], self.value)[0]
        return self.itf.decode(u * self.cl.bess_power, state, self.price[k], latent=False)


class Replay:
    """The set-points p (T, B) of the oracle mapped to the positions of k grid modes and back by the decoder in closed loop
    (latent=False: the set-points themselves through the decoder): what the latent space and the decoder lose."""

    def __init__(self, p, k=K_MODES, latent=True):
        self.p, self.k, self.latent = p, k, latent

    def reset(self, cl, profiles, E_init):
        self.itf, self.price = Interface(cl, self.k), profiles["price"]
        self.target = self.itf.positions(self.p) if self.latent else self.p

    def act(self, state):
        k = state["k"]
        return self.itf.decode(self.target[k], state, self.price[k], latent=self.latent)


# ------------------------------------------------------------------------------------------------------------- learning
def _start(cl, pr, E0, p):
    """Measurements along a teacher trajectory, at the set-points of the previous time interval (as in closed loop)."""
    load_p, load_q = cl.loads(pr["load"])
    p_prev = np.r_[np.zeros((1, cl.B)), p[:-1]]
    pf = nw.power_flow(cl, load_p, load_q, pv=cl.pv_available(pr["pv"]), bess=p_prev)
    E = nw.battery_energy(p.T, E0, cl.eta_c, cl.eta_d).T
    return pf, p_prev, np.r_[E0[None], E[:-1]]


def local_features(cl, itf, profiles, k, y, p_prev, E):
    """Input of the cluster-specific MLP: the context of JEDI, all normalized measurements, the state of charge and the
    previous set-points of each BESS."""
    return np.c_[context(cl, itf, profiles, k, E, y[:, -1], p_prev), y, E / cl.bess_energy, p_prev / cl.bess_power]


def _local_trajectory(name, day, E0, p):
    cl = cluster(name)
    itf = Interface(cl)
    pr = nw.day_profiles(day)
    pf, p_prev, E = _start(cl, pr, E0, p)
    X = local_features(cl, itf, pr, np.arange(nw.T), itf.measure(pf), p_prev, E)
    return X.astype(np.float32), (p / cl.bess_power).astype(np.float32)


def train_local(name, epochs=EPOCHS, seed=0):
    """Cluster-specific MLP trained on the teacher data of the cluster, as a correction of the economic plan like the policy of
    JEDI (cached in Logs/models)."""
    from JEDI.policy import load, save
    model = load(f"local_{name}")
    if model is None:
        data = teacher([name], "train")[name]
        ok = data["slack"] <= SLACK_TOL
        out = run_parallel(_local_trajectory, [(name, d, e, p) for d, e, p in
                                               zip(data["days"][ok], data["E0"][ok], data["p"][ok])])
        X, Y = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
        B = Y.shape[1]
        n_local = len(Interface(cluster(name)).mid) + 2 * B                        # measurements, SOC and previous set-points
        model = fit(X, Y, weights=np.full(B, 1 / B), epochs=epochs, augment=False, seed=seed, residual=np.ones(B),
                    plan_col=X.shape[1] - n_local - N_PLAN, beta=BETA)
        save(model, f"local_{name}")
    return model


class LocalMLP:
    def __init__(self, model):
        self.weights = model.numpy() if isinstance(model, MLP) else model

    def reset(self, cl, profiles, E_init):
        self.cl, self.profiles, self.itf = cl, profiles, Interface(cl)

    def act(self, state):
        k = state["k"]
        y = self.itf.measure({key: np.atleast_1d(v)[None] for key, v in state["pf"].items()})
        x = local_features(self.cl, self.itf, self.profiles, [k], y, state["p_prev"][None], state["E"][None])
        target = predict(self.weights, x)[0] * self.cl.bess_power
        return self.itf.decode(target, state, self.profiles["price"][k], latent=False)


# ------------------------------------------------------------------------------------------------------------------ GNN
N_NODE = 11


def adjacency(cl):
    """Normalized adjacency of the buses with self-loops, D^-1/2 (A + I) D^-1/2 (N, N)."""
    A = np.eye(cl.N)
    A[cl.f, cl.t] = A[cl.t, cl.f] = 1.0
    d = 1 / np.sqrt(A.sum(1))
    return (A * d[:, None] * d[None]).astype(np.float32)


def node_features(cl, itf, pf, p_prev, E, pv_avail, load_p):
    """Features of each bus (T, N, N_NODE): normalized voltage, slack bus, BESS, its state of charge, previous set-point and
    limits, PV rating and available PV, load, and the largest normalized active current of the adjacent branches. Powers are
    relative to the total BESS rating of the cluster."""
    T, N = len(p_prev), cl.N
    P = cl.bess_power.sum()
    V_min, V_max = cl.v_limits
    x = np.zeros((T, N, N_NODE), dtype=np.float32)
    x[:, :, 0] = (pf["V"] - (V_max + V_min) / 2) / ((V_max - V_min) / 2)
    x[:, 0, 1] = 1
    b = cl.bess_bus
    lo, hi = device_bounds(cl, E)
    x[:, b, 2] = 1
    x[:, b, 3] = E / cl.bess_energy
    x[:, b, 4] = p_prev / cl.bess_power
    x[:, b, 5], x[:, b, 6] = lo / cl.bess_power, hi / cl.bess_power
    np.add.at(x[:, :, 7], (slice(None), cl.pv_bus), cl.pv_rating / P)
    np.add.at(x[:, :, 8], (slice(None), cl.pv_bus), pv_avail / P)
    np.add.at(x[:, :, 9], (slice(None), cl.load_bus), load_p / P)
    I = np.abs(pf["I_act"])
    for col, buses in ((cl.f, None), (cl.t, None)):
        np.maximum.at(x[:, :, 10], (slice(None), col), I)
    return x


def _gnn_trajectory(name, day, E0, p):
    cl = cluster(name)
    itf = Interface(cl)
    pr = nw.day_profiles(day)
    pf, p_prev, E = _start(cl, pr, E0, p)
    xn = node_features(cl, itf, pf, p_prev, E, cl.pv_available(pr["pv"]), cl.loads(pr["load"])[0])
    xc = context(cl, itf, pr, np.arange(nw.T), E, itf.measure(pf)[:, -1], p_prev).astype(np.float32)
    return xn, xc, (p / cl.bess_power).astype(np.float32)


class GNN(nn.Module):
    """Graph convolutional network: the context is added to the features of each bus, then residual graph convolutions; the
    output at the BESS buses is a correction of the economic plan, as a share of the rating."""

    def __init__(self, n_ctx, hidden=64, layers=6, stats=None):
        super().__init__()
        self.inp = nn.Linear(N_NODE + n_ctx, hidden)
        self.conv = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.self_ = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        stats = stats or (np.zeros(N_NODE), np.ones(N_NODE), np.zeros(n_ctx), np.ones(n_ctx))
        for nme, v in zip(("mn", "sn", "mc", "sc"), stats):
            self.register_buffer(nme, torch.as_tensor(v, dtype=torch.float32))

    def forward(self, xn, xc, A, bess):
        plan = xc[:, [-N_PLAN]]
        xn, xc = (xn - self.mn) / self.sn, (xc - self.mc) / self.sc
        h = torch.relu(self.inp(torch.cat([xn, xc[:, None].expand(-1, xn.shape[1], -1)], -1)))
        for conv, slf in zip(self.conv, self.self_):
            h = h + torch.relu(slf(h) + conv(A @ h))
        return plan + torch.tanh(self.out(h[:, bess])[..., 0])


def gnn_data(names):
    """Node features, context and targets of the clusters along their teacher trajectories (training days)."""
    data = {}
    for name in names:
        rec = teacher([name], "train")[name]
        ok = rec["slack"] <= SLACK_TOL
        out = run_parallel(_gnn_trajectory, [(name, d, e, p) for d, e, p in
                                             zip(rec["days"][ok], rec["E0"][ok], rec["p"][ok])])
        cl = cluster(name)
        data[name] = dict(xn=np.concatenate([o[0] for o in out]), xc=np.concatenate([o[1] for o in out]),
                          y=np.concatenate([o[2] for o in out]), A=adjacency(cl), bess=cl.bess_bus.astype(int))
    return data


def train_gnn(names=None, epochs=30, batch=256, lr=1e-3, seed=0, tag="gnn"):
    """GNN trained on the clusters in names (default: the training clusters), cached in Logs/models/<tag>.pt."""
    names = nw.TRAINING if names is None else names
    path = LOGS / "models" / f"{tag}.pt"
    if path.exists():
        d = torch.load(path, map_location="cpu", weights_only=False)
        model = GNN(d["n_ctx"], stats=d["stats"])
        model.load_state_dict(d["state"])
        model.history = d["history"]
        return model.eval()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = gnn_data(names)
    xn_all = np.concatenate([d["xn"].reshape(-1, N_NODE) for d in data.values()])
    xc_all = np.concatenate([d["xc"] for d in data.values()])
    stats = (xn_all.mean(0), xn_all.std(0) + 1e-6, xc_all.mean(0), xc_all.std(0) + 1e-6)
    model = GNN(xc_all.shape[1], stats=stats).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    batches = [(n, i) for n, d in data.items() for i in range(0, len(d["y"]), batch)]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(batches), pct_start=0.1)
    tens = {n: dict(A=torch.as_tensor(d["A"], device=DEVICE), bess=torch.as_tensor(d["bess"], device=DEVICE))
            for n, d in data.items()}
    history = dict(train=[])
    for epoch in range(epochs):
        perms = {n: rng.permutation(len(d["y"])) for n, d in data.items()}
        total, count = 0.0, 0
        for j in rng.permutation(len(batches)):
            n, i = batches[j]
            idx = perms[n][i:i + batch]
            d = data[n]
            xn, xc, y = (torch.as_tensor(d[key][idx], device=DEVICE) for key in ("xn", "xc", "y"))
            loss = 2 * nn.functional.huber_loss(model(xn, xc, tens[n]["A"], tens[n]["bess"]), y, delta=BETA)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total, count = total + loss.item() * len(idx), count + len(idx)
        history["train"].append(total / count)
    model = model.cpu().eval()
    model.history = history
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), n_ctx=xc_all.shape[1], stats=stats, history=history), path)
    return model


class GNNController:
    def __init__(self, model):
        self.model = model

    def reset(self, cl, profiles, E_init):
        self.cl, self.profiles, self.itf = cl, profiles, Interface(cl)
        self.A = torch.as_tensor(adjacency(cl))
        self.bess = torch.as_tensor(cl.bess_bus.astype(int))

    @torch.no_grad()
    def act(self, state):
        cl, k = self.cl, state["k"]
        pf = {key: np.atleast_1d(v)[None] for key, v in state["pf"].items()}
        load_p = cl.loads(self.profiles["load"][[k]])[0]
        xn = node_features(cl, self.itf, pf, state["p_prev"][None], state["E"][None], state["pv_avail"][None], load_p)
        xc = context(cl, self.itf, self.profiles, [k], state["E"][None], self.itf.measure(pf)[:, -1],
                     state["p_prev"][None]).astype(np.float32)
        target = np.clip(self.model(torch.as_tensor(xn), torch.as_tensor(xc), self.A, self.bess)[0].numpy(), -1, 1) * cl.bess_power
        return self.itf.decode(target, state, self.profiles["price"][k], latent=False)
