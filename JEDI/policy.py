"""The shared policy of JEDI: features, imitation of the teacher, and the controller.

The policy sees the latent features of the encoder and a context that is the same for every cluster: the day-ahead prices of
the next hours, the forecast of the power at the PCC (normalized by its capacity), the time of day, the state of charge and an
economic plan, the dispatch of the BESSs without the grid. It returns the target latent positions, which the decoder turns into
set-points: a correction of the economic plan for the aggregate, and the positions of the grid modes. It is trained on the
training clusters by imitating the teacher, the perfect-foresight MPOPF: the targets are the latent positions of the teacher's
set-points, at the operating points that the teacher visits. The loss is nearly the absolute error (Huber), since the
set-points of the teacher switch between the limits and zero. The output, the loss and the size of the network were selected in
closed loop on the validation days.

    X, Y = samples(name, "train", k)         # features and targets of a cluster, cached in Logs/samples
    model = fit(X, Y, k)                     # shared MLP
    controller = JEDI(model)                 # for simulation.simulate, on any cluster
"""

import numpy as np
import torch
from torch import nn

from JEDI import networks as nw
from JEDI.dataset import LOGS, cluster, run_parallel, teacher
from JEDI.interface import K_MODES, W_MODES, Interface
from JEDI.mpopf import aggregate_dispatch, terminal_value

HOURS_AHEAD = 24                 # hours of prices and PCC forecasts in the context
PRICE_SCALE = 100.0              # EUR/MWh
SLACK_TOL = 1e-4                 # teacher solutions with a larger slack (limits not met) are not imitated
BETA = 0.005                     # Huber loss of the targets: linear for errors above this share of the rating
EPOCHS = 15
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------------------------------- features
def _hourly(x, k, pad):
    """Hourly means of x (T,) over the next HOURS_AHEAD hours from each time interval in k (n,), padded with pad."""
    ext = np.r_[x, np.full(4 * HOURS_AHEAD, pad)]
    idx = np.asarray(k)[:, None] + np.arange(4 * HOURS_AHEAD)[None]
    return ext[idx].reshape(len(idx), HOURS_AHEAD, 4).mean(-1)


def pcc_forecast(cl, itf, profiles):
    """Forecast of the normalized PCC power without control (T,), from the forecasts of the load and the PV."""
    P = profiles["load_forecast"] * cl.load_p.sum() - profiles["pv_forecast"] * cl.pv_rating.sum()
    return (P - itf.mid[-1]) / itf.half[-1]


def economic_plan(cl, price, k, E, value):
    """Economic dispatch of the aggregate BESS (without the grid) from each time interval in k (n,) with the stored energy E
    (n, B) to the end of the day: its power now and its hourly means ahead (n, 1 + HOURS_AHEAD), as a share of the rating."""
    out = np.zeros((len(k), 1 + HOURS_AHEAD))
    for i, (kk, e) in enumerate(zip(k, E)):
        u = aggregate_dispatch(cl, price[kk:], e, value)
        out[i] = np.r_[u[0], _hourly(u, [0], 0.0)[0]]
    return out


def context(cl, itf, profiles, k, E, y_pcc, p_prev, plan=True):
    """Context features (n, n_w) at the time intervals k (n,), with the stored energy E (n, B), the measured normalized PCC
    power y_pcc (n,) and the set-points p_prev (n, B) of the previous interval: prices (now, the value of stored energy, and the
    hourly prices ahead relative to now), the PCC forecast ahead and its error now, time, state of charge, size of the BESSs
    relative to the PCC capacity and (plan) the economic dispatch of the aggregate BESS without the grid."""
    k = np.asarray(k)
    price = profiles["price"]
    value = terminal_value(price)
    now = price[k]
    prices = (_hourly(price, k, value) - now[:, None]) / PRICE_SCALE
    forecast = pcc_forecast(cl, itf, profiles)
    ahead = _hourly(forecast, k, 0.0)
    uncontrolled = y_pcc + p_prev.sum(1) / itf.half[-1]                      # measured PCC power without the BESSs
    soc = E / cl.bess_energy
    agg = (E.sum(1) - cl.e_min.sum()) / (cl.e_max.sum() - cl.e_min.sum())
    phase = 2 * np.pi * k / nw.T
    size = np.full(len(k), cl.bess_power.sum() / itf.half[-1])
    duration = np.full(len(k), cl.bess_energy.sum() / cl.bess_power.sum() / 4)
    out = np.c_[now / PRICE_SCALE, np.full(len(k), value / PRICE_SCALE), prices, ahead, uncontrolled - forecast[k],
                np.sin(phase), np.cos(phase), (nw.T - k) / nw.T, agg, soc.min(1), soc.max(1), duration, size]
    return np.c_[out, economic_plan(cl, price, k, E, value)] if plan else out


N_PLAN = 1 + HOURS_AHEAD          # features of the economic plan, at the end of the context


def features(cl, itf, profiles, k, y, p_prev, E, plan=True):
    """Policy input (n, n_x): latent features of the encoder and the context."""
    return np.c_[itf.encode(y, p_prev, E), context(cl, itf, profiles, k, E, y[:, -1], p_prev, plan)]


def _trajectory(name, day, E0, p, k):
    """Features and targets along a teacher trajectory: the measurements at each time interval are taken at the set-points of
    the previous one, as in closed loop."""
    cl = cluster(name)
    itf = Interface(cl, k)
    pr = nw.day_profiles(day)
    load_p, load_q = cl.loads(pr["load"])
    p_prev = np.r_[np.zeros((1, cl.B)), p[:-1]]
    pf = nw.power_flow(cl, load_p, load_q, pv=cl.pv_available(pr["pv"]), bess=p_prev)
    E = nw.battery_energy(p.T, E0, cl.eta_c, cl.eta_d).T
    E_start = np.r_[E0[None], E[:-1]]
    X = features(cl, itf, pr, np.arange(nw.T), itf.measure(pf), p_prev, E_start)
    return X.astype(np.float32), itf.positions(p).astype(np.float32)


def _latent(name, day, E0, p, k):
    """Latent features and targets along a teacher trajectory, without the context (see _trajectory)."""
    cl = cluster(name)
    itf = Interface(cl, k)
    pr = nw.day_profiles(day)
    load_p, load_q = cl.loads(pr["load"])
    p_prev = np.r_[np.zeros((1, cl.B)), p[:-1]]
    pf = nw.power_flow(cl, load_p, load_q, pv=cl.pv_available(pr["pv"]), bess=p_prev)
    E = nw.battery_energy(p.T, E0, cl.eta_c, cl.eta_d).T
    z = itf.encode(itf.measure(pf), p_prev, np.r_[E0[None], E[:-1]])
    return z.astype(np.float32), itf.positions(p).astype(np.float32)


def samples(name, which="train", k=K_MODES):
    """Features X (n, n_x) and targets Y (n, k + 1) of a cluster along the teacher trajectories, cached in Logs/samples."""
    path = LOGS / "samples" / f"{name}_{which}_k{k}.npz"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = teacher([name], which)[name]
        ok = data["slack"] <= SLACK_TOL                                       # days on which the teacher meets all limits
        tasks = [(name, d, e, p, k) for d, e, p in zip(data["days"][ok], data["E0"][ok], data["p"][ok])]
        if k == K_MODES:
            out = run_parallel(_trajectory, tasks)
        else:                                                                 # the context does not depend on k: reuse it
            w = samples(name, which)[0][:, 4 * (K_MODES + 1) + 1:].reshape(len(tasks), nw.T, -1)
            out = [(np.c_[z, wi], y) for (z, y), wi in zip(run_parallel(_latent, tasks, chunksize=16), w)]
        np.savez_compressed(path, X=np.concatenate([o[0] for o in out]), Y=np.concatenate([o[1] for o in out]),
                            day=np.repeat(data["days"][ok], nw.T))
    d = np.load(path)
    return d["X"], d["Y"]


# ---------------------------------------------------------------------------------------------------------------- model
class MLP(nn.Module):
    """Multilayer perceptron with input normalization and a bounded output (tanh). residual (n_out,): the outputs that are
    corrections of the economic plan, whose set-point of the current interval (column plan_col of the input) is added to them."""

    def __init__(self, n_in, n_out, hidden=256, layers=3, mean=None, std=None, residual=None, plan_col=None):
        super().__init__()
        self.plan_col = plan_col
        self.register_buffer("residual", torch.zeros(n_out) if residual is None else torch.as_tensor(residual, dtype=torch.float32))
        dims = [n_in] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        self.body = nn.Sequential(*mods, nn.Linear(dims[-1], n_out))
        self.register_buffer("mean", torch.zeros(n_in) if mean is None else torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.ones(n_in) if std is None else torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x):
        out = torch.tanh(self.body((x - self.mean) / self.std))
        return out if self.plan_col is None else out + x[:, [self.plan_col]] * self.residual

    def numpy(self):
        """Weights for inference with numpy (fast for single samples)."""
        lin = [m for m in self.body if isinstance(m, nn.Linear)]
        return dict(mean=self.mean.cpu().numpy(), std=self.std.cpu().numpy(), plan_col=self.plan_col,
                    residual=self.residual.cpu().numpy(),
                    W=[m.weight.detach().cpu().numpy().T for m in lin], b=[m.bias.detach().cpu().numpy() for m in lin])


def predict(weights, x):
    """Output of an MLP for x (n, n_in) with the numpy weights of MLP.numpy()."""
    h = (x - weights["mean"]) / weights["std"]
    for i, (W, b) in enumerate(zip(weights["W"], weights["b"])):
        h = h @ W + b
        if i < len(weights["W"]) - 1:
            h = np.maximum(h, 0)
    out = np.tanh(h)
    if weights["plan_col"] is not None:
        out = np.clip(out + x[:, [weights["plan_col"]]] * weights["residual"], -1, 1)
    return out


def flip_columns(k):
    """Columns of the features of each grid mode i = 1..k: state, lower and upper end of the range (see Interface.encode)."""
    return [(4 * i, 4 * i + 1, 4 * i + 2) for i in range(1, k + 1)]


def fit(X, Y, k=K_MODES, weights=None, epochs=40, batch=1024, lr=1e-3, weight_decay=1e-5, hidden=256, layers=3,
        augment=True, X_val=None, Y_val=None, seed=0, verbose=False, residual=None, plan_col=None, beta=None):
    """Train the shared MLP on the features X and targets Y by weighted least squares (weights per channel: 1 for the
    aggregate and W_MODES for the grid modes); beta: Huber loss, linear for errors above beta. augment: flip the sign of each grid mode at random, so that the policy does not
    depend on the sign of the singular vectors. Returns the model (on the CPU) with its learning curves (model.history)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    w = torch.tensor(np.r_[1.0, np.full(Y.shape[1] - 1, W_MODES)] if weights is None else weights, dtype=torch.float32,
                     device=DEVICE)
    mean, std = X.mean(0), X.std(0) + 1e-6
    model = MLP(X.shape[1], Y.shape[1], hidden, layers, mean, std, residual, plan_col).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(X) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Xt, Yt = torch.as_tensor(X, device=DEVICE), torch.as_tensor(Y, device=DEVICE)
    cols = flip_columns(Y.shape[1] - 1)
    history = dict(train=[], val=[])

    def loss_of(xb, yb):
        if beta is not None:
            return (2 * nn.functional.huber_loss(model(xb), yb, reduction="none", delta=beta) * w).sum(1).mean()
        return ((model(xb) - yb) ** 2 * w).sum(1).mean()

    for epoch in range(epochs):
        model.train()
        perm = torch.as_tensor(rng.permutation(len(X)), device=DEVICE)
        total = 0.0
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            xb, yb = Xt[idx].clone(), Yt[idx].clone()
            if augment:
                for m, (cx, clo, chi) in enumerate(cols, start=1):
                    s = torch.rand(len(idx), device=DEVICE) < 0.5
                    lo, hi = xb[s, clo].clone(), xb[s, chi].clone()
                    xb[s, cx], xb[s, clo], xb[s, chi] = -xb[s, cx], -hi, -lo
                    yb[s, m] = -yb[s, m]
            loss = loss_of(xb, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        history["train"].append(total / len(X))
        if X_val is not None:
            history["val"].append(evaluate_loss(model, X_val, Y_val, w))
        if verbose:
            print(epoch, history["train"][-1], history["val"][-1] if history["val"] else "")
    model = model.cpu().eval()
    model.history = history
    return model


@torch.no_grad()
def evaluate_loss(model, X, Y, w=None):
    """Weighted mean squared error of the model on X, Y."""
    model.eval()
    dev = next(model.parameters()).device
    w = torch.tensor(np.r_[1.0, np.full(Y.shape[1] - 1, W_MODES)], device=dev) if w is None else w.to(dev)
    out = []
    for i in range(0, len(X), 65536):
        xb = torch.as_tensor(X[i:i + 65536], device=dev)
        yb = torch.as_tensor(Y[i:i + 65536], device=dev)
        out.append(((model(xb) - yb) ** 2 * w).sum(1).sum().item())
    model.train()
    return sum(out) / len(X)


def save(model, name, **meta):
    path = LOGS / "models" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), n_in=model.body[0].in_features, n_out=model.body[-1].out_features,
                    hidden=model.body[0].out_features, layers=sum(isinstance(m, nn.Linear) for m in model.body) - 1,
                    history=getattr(model, "history", None), meta=meta, plan_col=model.plan_col), path)


def load(name):
    """Model saved with save(), or None."""
    path = LOGS / "models" / f"{name}.pt"
    if not path.exists():
        return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    model = MLP(d["n_in"], d["n_out"], d["hidden"], d["layers"], plan_col=d.get("plan_col"))
    model.load_state_dict(d["state"], strict="plan_col" in d)
    model.history, model.meta = d["history"], d["meta"]
    return model.eval()


# ----------------------------------------------------------------------------------------------------------- controller
class JEDI:
    """Controller: encoder, shared policy and decoder. model: the MLP saved by train (its metadata gives the number of grid
    modes k and whether the context has the economic plan); decode=False: device limits only (ablation)."""

    def __init__(self, model, decode=True):
        meta = getattr(model, "meta", None) or {}
        self.weights = model.numpy()
        self.k, self.plan, self.constrained = meta.get("k", K_MODES), meta.get("plan", True), decode

    def reset(self, cl, profiles, E_init):
        self.cl, self.profiles = cl, profiles
        self.itf = Interface(cl, self.k)

    def act(self, state):
        cl, itf, k = self.cl, self.itf, state["k"]
        pf = {key: np.atleast_1d(v)[None] for key, v in state["pf"].items()}
        y = itf.measure(pf)
        x = features(cl, itf, self.profiles, [k], y, state["p_prev"][None], state["E"][None], self.plan)
        target = predict(self.weights, x)[0]
        if not self.constrained:                                                # ablation: device limits only
            return _unconstrained(itf, target, state, self.profiles["price"][k])
        return itf.decode(target, state, self.profiles["price"][k])


def _unconstrained(itf, target, state, price):
    """Set-points with the target positions within the device limits only (no grid limits); curtailment at negative prices."""
    from JEDI.interface import device_bounds
    cl = itf.cl
    lo, hi = device_bounds(cl, state["E"])
    a = np.clip(itf.reconstruct(target), lo, hi)
    c = state["pv_avail"] if price < 0 else np.zeros(cl.G)
    return a, c


# ------------------------------------------------------------------------------------------------------------- training
VALIDATION = nw.TRAIN_DAYS[::10]          # training days held out for validation


def dataset(names, k=K_MODES, plan=True):
    """Features and targets of the clusters in names (training days), split into training and validation days."""
    X, Y, Xv, Yv = [], [], [], []
    for name in names:
        x, y = samples(name, "train", k)
        day = np.load(LOGS / "samples" / f"{name}_train_k{k}.npz")["day"]
        if not plan:
            x = x[:, :-N_PLAN]
        val = np.isin(day, VALIDATION)
        X.append(x[~val]), Y.append(y[~val]), Xv.append(x[val]), Yv.append(y[val])
    return np.concatenate(X), np.concatenate(Y), np.concatenate(Xv), np.concatenate(Yv)


def train(names=None, k=K_MODES, plan=True, tag=None, epochs=EPOCHS, seed=0, **kw):
    """Shared policy trained on the clusters in names (default: the training clusters), saved as Logs/models/<tag>.pt
    (default tag: jedi_k<k>, with _noplan without the economic plan). The aggregate output is a correction of the economic plan.
    Returns the cached model if it exists."""
    names = nw.TRAINING if names is None else names
    tag = tag or f"jedi_k{k}" + ("" if plan else "_noplan")
    model = load(tag)
    if model is None:
        X, Y, Xv, Yv = dataset(names, k, plan)
        if plan:
            kw = dict(residual=np.r_[1.0, np.zeros(k)], plan_col=X.shape[1] - N_PLAN, **kw)
        model = fit(X, Y, k, epochs=epochs, X_val=Xv, Y_val=Yv, seed=seed, **{"beta": BETA, **kw})
        save(model, tag, k=k, plan=plan, names=list(names), n_train=len(X), n_val=len(Xv), epochs=epochs)
        model = load(tag)
    return model
