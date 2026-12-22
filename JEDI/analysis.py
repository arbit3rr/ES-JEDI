"""Evaluation: closed-loop runs of the methods on the test days, in parallel and cached in Logs/results, and their metrics.

    df = run("JEDI", names)                  # one row per cluster and test day
    table = summary({"JEDI": df, ...})       # metrics per method (and cluster)

The savings of a method are the cost of NoStorage minus its cost, as a share of the savings of the teacher (the perfect-foresight
MPOPF) on the same days.
"""
import pickle
from functools import lru_cache

import numpy as np
import pandas as pd

from JEDI import networks as nw
from JEDI.dataset import LOGS, SOC_TEST, cluster, initial_energy, run_parallel, teacher
from JEDI.simulation import evaluate, simulate

KEEP = ("cost", "energy", "degradation", "stored_value", "curtailed", "throughput", "losses", "violations", "violations_v",
        "violations_i", "violations_p", "max_violation_v", "max_overload", "max_pcc_violation", "soc_violation")


@lru_cache(maxsize=None)
def _model(kind, tag):
    from JEDI import comparison as cp, policy
    if kind == "mlp":
        return policy.load(tag)
    if kind == "gnn":
        return cp.train_gnn(None, tag=tag)
    raise ValueError(kind)


def make(method, name, day=None):
    """Controller of a method for the cluster name (and the day, for the replays). Methods: Uncontrolled, No storage,
    Myopic OPF, ED + filter, MPC, Local MLP, GNN, JEDI, the variants of JEDI 'JEDI <tag>' with the model
    Logs/models/<tag>.pt and 'JEDI <tag> unconstrained' without the grid limits in the decoder, and the replays of the oracle
    'Replay' (K_MODES grid modes), 'Replay k<k>' and 'Replay device' (the set-points through the decoder)."""
    from JEDI import comparison as cp, policy
    if method.startswith("Replay"):
        data = teacher([name], "test")[name]
        p = data["p"][list(data["days"]).index(day)]
        arg = method.split()[1] if len(method.split()) > 1 else None
        if arg == "device":
            return cp.Replay(p, latent=False)
        return cp.Replay(p, int(arg[1:])) if arg else cp.Replay(p)
    simple = {"Uncontrolled": cp.Uncontrolled, "No storage": cp.NoStorage, "Myopic OPF": cp.Myopic,
              "ED + filter": cp.EDFilter, "MPC": cp.MPC}
    if method in simple:
        return simple[method]()
    if method == "Local MLP":
        return cp.LocalMLP(_model("mlp", f"local_{name}"))
    if method == "GNN":
        return cp.GNNController(_model("gnn", "gnn"))
    if method.startswith("JEDI"):
        parts = method.split()
        tag = parts[1] if len(parts) > 1 else "jedi_k2"
        return policy.JEDI(_model("mlp", tag), decode="unconstrained" not in method)
    raise ValueError(method)


def _run(method, name, day, trajectories):
    cl = cluster(name)
    pr = nw.day_profiles(day)
    E0 = initial_energy(cl, SOC_TEST)
    res = simulate(cl, pr, E0, make(method, name, day))
    row = dict(method=method, cluster=name, day=day, **{key: res[key] for key in KEEP},
               time_mean=float(res["time"].mean()), time_max=float(res["time"].max()), E_end=float(res["E"][-1].sum()))
    traj = None
    if trajectories:
        traj = dict(p=res["p"], c=res["c"].sum(1), E=res["E"].sum(1), P_pcc=res["P_pcc"], V_max=res["V"][:, 1:].max(1),
                    V_min=res["V"][:, 1:].min(1), I_max=res["I"].max(1))
    return row, traj


def _oracle(name, day, p, c):
    cl = cluster(name)
    pr = nw.day_profiles(day)
    res = evaluate(cl, pr, p, c, initial_energy(cl, SOC_TEST))
    row = dict(method="Oracle", cluster=name, day=day, **{key: res[key] for key in KEEP}, time_mean=np.nan,
               time_max=np.nan, E_end=float(res["E"][-1].sum()))
    traj = dict(p=res["p"], c=res["c"].sum(1), E=res["E"].sum(1), P_pcc=res["P_pcc"], V_max=res["V"][:, 1:].max(1),
                V_min=res["V"][:, 1:].min(1), I_max=res["I"].max(1))
    return row, traj


def run(method, names=None, days=None, trajectories=True, workers=None, refresh=False):
    """Closed-loop results of a method on the test days of the clusters (DataFrame, one row per cluster and day), cached in
    Logs/results/<method>.pkl together with the trajectories (dict (cluster, day) -> arrays)."""
    names = list(nw.CLUSTERS) if names is None else names
    days = nw.TEST_DAYS if days is None else days
    path = LOGS / "results" / f"{method.replace(' ', '_').replace('/', '_')}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    cached = pickle.load(open(path, "rb")) if path.exists() and not refresh else dict(rows=[], traj={})
    done = {(r["cluster"], r["day"]) for r in cached["rows"]}
    todo = [(n, d) for n in names for d in days if (n, d) not in done]
    if todo:
        if method == "Oracle":
            data = teacher(sorted({n for n, _ in todo}), "test")
            tasks = []
            for n, d in todo:
                i = list(data[n]["days"]).index(d)
                tasks.append((n, d, data[n]["p"][i], data[n]["c"][i]))
            out = run_parallel(_oracle, tasks, **({} if workers is None else dict(workers=workers)))
        else:
            order = sorted(todo, key=lambda t: -cluster(t[0]).N)
            out = run_parallel(_run, [(method, n, d, trajectories) for n, d in order],
                               **({} if workers is None else dict(workers=workers)))
        for row, traj in out:
            cached["rows"].append(row)
            if traj is not None:
                cached["traj"][(row["cluster"], row["day"])] = traj
        pickle.dump(cached, open(path, "wb"))
    df = pd.DataFrame(cached["rows"])
    df = df[df.cluster.isin(names) & df.day.isin(days)].reset_index(drop=True)
    df.attrs["traj"] = cached["traj"]
    return df


def timing(methods, days=None, refresh=False):
    """Mean computation time per decision (ms), DataFrame clusters x methods, measured one run after the other with one thread on
    the given test days (default: two), and cached in Logs/timing.pkl. The times of run() are measured while many runs share the
    processor and are not used."""
    from threadpoolctl import threadpool_limits
    path = LOGS / "timing.pkl"
    table = pickle.load(open(path, "rb")) if path.exists() and not refresh else {}
    days = nw.TEST_DAYS[20:41:20] if days is None else days
    with threadpool_limits(1):
        for m in methods:
            for name in nw.CLUSTERS:
                if (name, m) not in table:
                    table[(name, m)] = 1e3 * np.mean([_run(m, name, d, False)[0]["time_mean"] for d in days])
                    pickle.dump(table, open(path, "wb"))
    return pd.Series(table).unstack(1).loc[list(nw.CLUSTERS), list(methods)]


def trajectories(method):
    """Trajectories of a method stored by run()."""
    path = LOGS / "results" / f"{method.replace(' ', '_').replace('/', '_')}.pkl"
    return pickle.load(open(path, "rb"))["traj"]


def summary(results, by="all", reference="No storage", oracle="Oracle"):
    """Metrics per method from results {method: DataFrame}, per cluster (by="cluster") or averaged over the clusters (by="all")
    or over the training and the unseen clusters (by="group"), so that each cluster counts the same:
        savings         cost of the reference minus the cost of the method over the test days of a cluster, as a share of the
                        same for the oracle (%)
        cost            cost over the test days (kEUR, per cluster only)
        violations      time intervals with a violation of any limit (% of all), and by kind: voltage, branch, pcc
        days_violated   days with at least one violation (%)
        max_v, max_i, max_p   largest violation: voltage (p.u.), branch overload and PCC excess (% of the rating)
        curtailed, throughput  PV curtailment and BESS throughput (MWh over the test days, per cluster only)
        time, time_max  mean and largest computation time per decision (ms)"""
    ref = results[reference].set_index(["cluster", "day"])["cost"]
    best = results[oracle].set_index(["cluster", "day"])["cost"]
    rows = []
    for method, df in results.items():
        for name, g in df.groupby("cluster", sort=False):
            idx = pd.MultiIndex.from_frame(g[["cluster", "day"]])
            saving = (ref.loc[idx].to_numpy() - g.cost.to_numpy()).sum()
            possible = (ref.loc[idx].to_numpy() - best.loc[idx].to_numpy()).sum()
            n_steps = len(g) * nw.T
            rows.append(dict(method=method, cluster=name, group=nw.CLUSTERS[name][2], savings=100 * saving / possible,
                             cost=g.cost.sum() / 1e3, violations=100 * g.violations.sum() / n_steps,
                             voltage=100 * g.violations_v.sum() / n_steps, branch=100 * g.violations_i.sum() / n_steps,
                             pcc=100 * g.violations_p.sum() / n_steps, days_violated=100 * (g.violations > 0).mean(),
                             max_v=g.max_violation_v.max(), max_i=100 * g.max_overload.max(),
                             max_p=100 * g.max_pcc_violation.max(), curtailed=g.curtailed.sum(),
                             throughput=g.throughput.sum(), time=1e3 * g.time_mean.mean(), time_max=1e3 * g.time_max.max(),
                             days=len(g)))
    per = pd.DataFrame(rows)
    if by == "cluster":
        return per.drop(columns="group").set_index(["method", "cluster"])
    agg = dict(savings="mean", violations="mean", voltage="mean", branch="mean", pcc="mean", days_violated="mean",
               max_v="max", max_i="max", max_p="max", time="mean", time_max="max", days="sum")
    return per.groupby(["method"] + (["group"] if by == "group" else []), sort=False).agg(agg)


def pcc_excess(df):
    """Energy imported above the import capacity plus exported above the export capacity (MWh) per cluster, summed over the
    days of a result of run(), from its trajectories."""
    out = {}
    for name, day in zip(df.cluster, df.day):
        P = df.attrs["traj"][(name, day)]["P_pcc"]
        imp, exp = cluster(name).pcc_limits
        out[name] = out.get(name, 0.0) + nw.DT * np.clip(np.maximum(P - imp, -P - exp), 0, None).sum()
    return pd.Series(out)
