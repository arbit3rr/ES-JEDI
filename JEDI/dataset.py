"""Teacher data and parallel runs.

The teacher is the perfect-foresight MPOPF (mpopf.solve_mpopf). It is solved for every cluster and day, from random initial
states of charge for the training days and from half-full BESSs for the test days, in parallel, and cached in Logs/teacher.

    data = teacher(names, "train")       # dict name -> arrays: days, E0 (n, B), p (n, T, B), c (n, T, G), slack, time
    results = run_parallel(fn, tasks)    # fn(*task) for each task, in worker processes
"""
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from JEDI import networks as nw, mpopf

LOGS = Path(__file__).resolve().parents[1] / "Logs"
SOC_TRAIN = (0.2, 0.8)          # initial state of charge of each BESS for training: uniform in this range
N_INIT = 2                      # initial states per training day
SOC_TEST = 0.5                  # initial state of charge on the test days
WORKERS = int(os.environ.get("JEDI_WORKERS", max(1, min(16, (os.cpu_count() or 2) - 2))))
SETS = {"train": nw.TRAIN_DAYS, "test": nw.TEST_DAYS}


@lru_cache(maxsize=None)
def cluster(name):
    """Cluster by name, built once per process."""
    return nw.build_cluster(name)


def _init_worker():
    """One thread per worker process for the linear algebra (and for torch, which is imported later in the worker)."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except ImportError:
        pass
    import warnings
    warnings.simplefilter("ignore")


def run_parallel(fn, tasks, workers=WORKERS, chunksize=1):
    """[fn(*task) for task in tasks], in worker processes (fn must be a module-level function)."""
    if workers <= 1 or len(tasks) <= 1:
        return [fn(*t) for t in tasks]
    with ProcessPoolExecutor(workers, initializer=_init_worker) as pool:
        return list(pool.map(fn, *zip(*tasks), chunksize=chunksize))


def initial_energy(cl, soc):
    """Stored energy (B,) in MWh at the state of charge soc (share of the capacity, scalar or (B,))."""
    return np.broadcast_to(soc, (cl.B,)) * cl.bess_energy


def _solve(name, day, E0):
    cl = cluster(name)
    start = time.perf_counter()
    try:
        sol = mpopf.solve_mpopf(cl, nw.day_profiles(day), E0)
    except RuntimeError:                                     # not solved: left out of the data (slack = nan)
        return dict(p=np.zeros((nw.T, cl.B)), c=np.zeros((nw.T, cl.G)), slack=np.nan, iterations=0,
                    time=time.perf_counter() - start, objective=np.nan)
    return dict(p=sol["p"], c=sol["c"], slack=float(sol["slack"].max()), iterations=sol["iterations"],
                time=time.perf_counter() - start, objective=sol["objective"])


def teacher(names, which="train", workers=WORKERS, seed=0):
    """Teacher solutions of the clusters in names on the training or test days (which), cached in Logs/teacher."""
    folder = LOGS / "teacher"
    folder.mkdir(parents=True, exist_ok=True)
    days = SETS[which]
    missing = [n for n in names if not (folder / f"{n}_{which}.npz").exists()]
    if missing:
        tasks = []
        for n in missing:
            cl = cluster(n)
            rng = np.random.default_rng([seed, list(nw.CLUSTERS).index(n)])
            for d in days:
                for _ in range(N_INIT if which == "train" else 1):
                    soc = rng.uniform(*SOC_TRAIN, cl.B) if which == "train" else SOC_TEST
                    tasks.append((n, d, initial_energy(cl, soc)))
        order = np.argsort([-cluster(t[0]).N for t in tasks], kind="stable")     # large clusters first
        out = run_parallel(_solve, [tasks[i] for i in order], workers)
        results = [None] * len(tasks)
        for i, r in zip(order, out):
            results[i] = r
        for n in missing:
            idx = [i for i, t in enumerate(tasks) if t[0] == n]
            np.savez_compressed(folder / f"{n}_{which}.npz", days=np.array([tasks[i][1] for i in idx]),
                                E0=np.array([tasks[i][2] for i in idx]), p=np.array([results[i]["p"] for i in idx]),
                                c=np.array([results[i]["c"] for i in idx]),
                                slack=np.array([results[i]["slack"] for i in idx]),
                                iterations=np.array([results[i]["iterations"] for i in idx]),
                                time=np.array([results[i]["time"] for i in idx]),
                                objective=np.array([results[i]["objective"] for i in idx]))
    out = {}
    for n in names:
        d = dict(np.load(folder / f"{n}_{which}.npz"))
        ok = np.isfinite(d["slack"])
        out[n] = {key: v[ok] for key, v in d.items()}
    return out
