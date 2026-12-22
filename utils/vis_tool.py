"""Plotting helpers for JEDI (IEEE two-column layout: single column 3.5 in, double column 7.16 in).

Pass name="<subsection>/<figure>" to a plot function to also save it as a 600 dpi PNG under SAVE_DIR (set by apply_style).
Figures with several panels are saved per panel (name_<panel>.png) with a separate legend (name_legend.png), so that they can be
combined with subfigures in LaTeX. All panels of a figure have the same plot box. The style follows the
schematics of the method (schematics.py): purple is learned, green is computed from the model of a cluster, grey is training and
amber is zero-shot; thin frame, no grid. Methods keep one color wherever they appear (METHOD_STYLES); limits are red and
dashed.
"""
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

LEARN, LEARN_BG = "#3F3A9E", "#EEEDFA"        # learned and shared
PHYS, PHYS_BG = "#0B6E58", "#E4F3EE"          # computed per cluster
AMBER, AMBER_BG = "#D08300", "#FBF1DF"        # zero-shot, MPC
INK, GREY, LIGHT, RED = "#1E1E1E", "#7F7F7F", "#C9C9C9", "#B3261E"
FRAME = "#A6A6A6"
SINGLE = 3.5        # in, IEEE single column
DOUBLE = 7.16       # in, IEEE double column
ROW = 1.25          # in, height of one row of plots
TALL = 1.75         # in, height of the plots of the comparison
SAVE_DIR = None
SAVE_DPI = 600

ZERO = "#8c8c8c"
LIMIT_STYLE = dict(color=RED, ls=(0, (4, 2)), lw=0.8)
METHOD_STYLES = {
    "JEDI": dict(color=LEARN, lw=1.2),
    "ED + filter": dict(color=PHYS, lw=1.0),
    "MPC": dict(color=AMBER, lw=1.0),
    "Oracle": dict(color=INK, lw=0.9, ls=(0, (1, 1))),
    "GNN": dict(color="#8E8AD0", lw=1.0),
    "Local MLP": dict(color="#8E8AD0", lw=1.0),
    "Myopic OPF": dict(color="#6DB5A3", lw=1.0),
    "No storage": dict(color=LIGHT, lw=0.9),
}
METHOD_MARKERS = {"JEDI": "o", "GNN": "D", "Local MLP": "X", "ED + filter": "s", "MPC": "^", "Myopic OPF": "v"}
GROUP_STYLES = {"training": dict(color=GREY, marker="o"), "unseen": dict(color=AMBER, marker="s")}
GROUP_FILLS = {"training": "#ECECEC", "unseen": AMBER_BG}


def apply_style(paper=True, save_dir=None):
    """Matplotlib style; paper=True uses Times New Roman at publication size."""
    global SAVE_DIR
    plt.rcParams.update({
        "figure.dpi": 150 if paper else 110,
        "axes.grid": False, "axes.xmargin": 0,
        "axes.edgecolor": FRAME, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": FRAME, "ytick.color": FRAME, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.labelpad": 2, "font.size": 9 if paper else 10, "axes.titlesize": "medium", "axes.labelsize": "medium",
        "xtick.labelsize": "small", "ytick.labelsize": "small", "legend.fontsize": "x-small", "legend.frameon": False,
        "legend.handlelength": 1.5, "legend.handletextpad": 0.5, "legend.columnspacing": 1.0,
        "legend.labelspacing": 0.3, "legend.borderaxespad": 0.2, "lines.linewidth": 0.9 if paper else 1.5,
        "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round", "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
    })
    if paper:
        plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
                             "mathtext.fontset": "stix"})
    SAVE_DIR = save_dir
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)


def save(fig, name, crop=True):
    """Save the figure as SAVE_DIR/name.png (600 dpi) if name and SAVE_DIR are set; crop=False keeps the exact figure size, so
    that the panels of a figure match."""
    if name and SAVE_DIR:
        path = os.path.join(SAVE_DIR, f"{name}.png")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with plt.rc_context({"savefig.bbox": "tight" if crop else "standard"}):
            fig.savefig(path, dpi=SAVE_DPI)


def _finish(fig, name):
    save(fig, name)
    return fig


def panel(width=SINGLE / 2, height=ROW, left=0.42, right=0.08, bottom=0.32, top=0.06):
    """Figure with one plot box at fixed margins (in), so that panels of the same size line up in the paper."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([left / width, bottom / height, 1 - (left + right) / width, 1 - (bottom + top) / height])
    return fig, ax


def save_legend(handles, labels, name, ncol=None):
    """Legend as a figure of its own, cropped to its entries."""
    fig = plt.figure(figsize=(SINGLE, 0.2))
    fig.legend(handles, labels, ncol=ncol or len(labels), loc="center", fontsize="x-small", borderaxespad=0)
    save(fig, name)
    return fig


def time_axis(ax, every=6, label=True):
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 24.1, every))
    if label:
        ax.set_xlabel("Time (h)")


def style(method):
    return METHOD_STYLES.get(method, dict(color=GREY, lw=0.8))


# ------------------------------------------------------------------------------------------------------------ setup
def marker(method):
    """Marker of a method in the plots per cluster."""
    return dict(color=style(method)["color"], marker=METHOD_MARKERS[method], ms=4.2 if method == "JEDI" else 3.4, mew=0)


def plot_profiles(profiles, days, name=None):
    """Day-ahead price (top) and load and PV (bottom, share of the annual peak) over consecutive days."""
    x = profiles[profiles.date.isin(days)]
    t = np.arange(len(x)) / 4
    fig, axes = plt.subplots(2, 1, figsize=(SINGLE, 1.9), sharex=True, gridspec_kw=dict(hspace=0.14))
    axes[0].plot(t, x.price, color=INK, lw=0.8)
    axes[0].axhline(0, color=ZERO, lw=0.5)
    axes[0].set_ylabel("Price\n(EUR/MWh)")
    axes[1].plot(t, x.load, color=LEARN, lw=1.0, label="Load")
    axes[1].plot(t, x.load_forecast, color=LEARN, lw=0.8, ls=":", label="Load forecast")
    axes[1].plot(t, x.pv, color=AMBER, lw=1.0, label="PV")
    axes[1].plot(t, x.pv_forecast, color=AMBER, lw=0.8, ls=":", label="PV forecast")
    axes[1].set_ylabel("Share of\npeak (-)")
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(*axes[1].get_legend_handles_labels(), ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[1].set_xticks(np.arange(0, 24 * len(days) + 1, 24))
    axes[1].set_xlabel("Time (h)")
    for ax in axes:
        ax.set_xlim(0, 24 * len(days))
    fig.align_ylabels(axes)
    return _finish(fig, name)


# ----------------------------------------------------------------------------------------------------- latent space
def plot_spectra(spectra, roles, name=None):
    """Singular values of the normalized Jacobian of the redistributions, relative to the largest, per cluster."""
    fig, ax = panel()
    for cl_name, s in spectra.items():
        g = GROUP_STYLES[roles[cl_name]]
        ax.plot(np.arange(1, len(s) + 1), s / s[0], ms=2.4, lw=0.8, mew=0, alpha=0.9, **g)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Grid mode $i$")
    ax.set_ylabel(r"$\sigma_i/\sigma_1$")
    ax.set_xticks([1, 5, 10, 15])
    ax.set_xlim(0, max(map(len, spectra.values())) + 1)
    save(fig, name, crop=False)
    return fig


def plot_replay(table, roles, name=None):
    """Savings of the oracle that remain when its latent positions are decoded in closed loop, against the number of grid
    modes k (table: rows k, columns clusters, in %): mean and range of the training and of the unseen clusters."""
    fig, ax = panel()
    k = table.index.to_numpy()
    for group in ("training", "unseen"):
        t = table[[c for c in table if roles[c] == group]]
        ax.fill_between(k, t.min(axis=1), t.max(axis=1), color=GROUP_STYLES[group]["color"], alpha=0.18, lw=0)
        ax.plot(k, t.mean(axis=1), ms=3, lw=1.0, mew=0, **GROUP_STYLES[group])
    ax.set_xticks(k)
    ax.set_xlim(-0.15, k.max() + 0.15)
    ax.set_ylim(None, 100.2)
    ax.set_xlabel("Number of grid modes $k$")
    ax.set_ylabel("Savings (%)")
    save(fig, name, crop=False)
    return fig


def group_legend(name=None):
    """Legend of the training and the unseen clusters."""
    handles = [Line2D([], [], lw=1.0, ms=3, mew=0, **GROUP_STYLES[g]) for g in ("training", "unseen")]
    return save_legend(handles, ["Training clusters", "Unseen clusters"], name)


def plot_learning(history, name=None):
    """Training and validation loss per epoch."""
    fig, ax = panel(width=SINGLE, left=0.46)
    ep = np.arange(1, len(history["train"]) + 1)
    ax.plot(ep, history["train"], color=LEARN, label="Training")
    ax.plot(ep, history["val"], color=AMBER, label="Validation")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right")
    save(fig, name, crop=False)
    return fig


# ------------------------------------------------------------------------------------------------------- comparison
def plot_savings(savings, roles, methods, name=None, width=4.75, ylim=None, final=None):
    """Savings of the methods per cluster (savings: index clusters, columns methods, in % of the oracle), the training clusters
    first, on the background colors of the cluster figure. final (same shape, bool): preliminary values get open markers. Also
    saves the legend of the methods."""
    fig, ax = panel(width=width, height=TALL, bottom=0.44, top=0.2)
    clusters = sorted(savings.index, key=lambda c: roles[c] != "training")
    n_train = sum(roles[c] == "training" for c in clusters)
    for lo, hi, group, title in ((-0.5, n_train - 0.5, "training", "Training clusters"),
                                 (n_train - 0.5, len(clusters) - 0.5, "unseen", "Unseen clusters")):
        ax.axvspan(lo, hi, color=GROUP_FILLS[group], lw=0, zorder=0)
        ax.annotate(title, ((lo + hi) / 2, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize="small")
    shift = np.linspace(-0.26, 0.26, len(methods))
    for m, dx in zip(methods, shift):
        for i, c in enumerate(clusters):
            style_c = marker(m)
            if final is not None and not final.loc[c, m]:
                style_c = {**style_c, "mfc": "white", "mec": style_c["color"], "mew": 0.8, "ms": style_c["ms"] - 0.6}
            ax.plot(i + dx, savings.loc[c, m], lw=0, zorder=3, **style_c)
    ax.set_xticks(range(len(clusters)), [c.replace(" meshed", "\nmeshed").replace("Kerber ", "Kerber\n").replace("Oberrhein ", "Oberrhein\n")
                                         for c in clusters])
    ax.set_xlim(-0.5, len(clusters) - 0.5)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel("Savings (%)")
    save(fig, name, crop=False)
    if name:
        save_legend([Line2D([], [], lw=0, **marker(m)) for m in methods], methods, f"{name}_legend")
    return fig


def plot_scaling(times, sizes, methods, name=None):
    """Computation time per decision (ms) against the number of buses, one point per cluster (times: index clusters, columns
    methods). Same height and markers as plot_savings."""
    fig, ax = panel(width=DOUBLE - 4.75, height=TALL, bottom=0.44, top=0.2)
    for m in methods:
        ax.plot([sizes[c] for c in times.index], times[m], lw=0, **marker(m))
    ax.set_yscale("log")
    ax.set_xlim(0, 1.08 * max(sizes.values()))
    ax.set_xlabel("Number of buses")
    ax.set_ylabel("Time (ms)")
    save(fig, name, crop=False)
    return fig


# -------------------------------------------------------------------------------------------------------- operation
def plot_day(traj, cl, price, methods, name=None, soc0=0.5):
    """One day of a cluster: price, PCC power with its limits, aggregate BESS power and state of charge, one panel each, and the
    legend (traj: {method: trajectory from analysis.run}). Powers in kW for low-voltage clusters. Returns the figures."""
    t = np.arange(96) / 4
    capacity = cl.bess_energy.sum()
    scale, unit = (1e3, "kW") if cl.bess_power.sum() < 1 else (1.0, "MW")
    figs = {}
    fig, ax = panel()
    ax.step(np.r_[t, 24], np.r_[price, price[-1]], where="post", color=INK, lw=0.8)
    ax.axhline(0, color=ZERO, lw=0.5)
    ax.set_ylabel("Price (EUR/MWh)")
    figs["price"] = fig
    imp, exp = cl.pcc_limits
    for key, label in (("pcc", f"PCC power ({unit})"), ("bess", f"BESS power ({unit})"), ("soc", "SOC (%)")):
        fig, ax = panel()
        for m in methods:
            tr = traj[m]
            if key == "soc":
                ax.plot(np.r_[t, 24], 100 * np.r_[soc0, tr["E"] / capacity], **style(m))
            else:
                y = scale * (tr["P_pcc"] if key == "pcc" else tr["p"].sum(1))
                ax.step(np.r_[t, 24], np.r_[y, y[-1]], where="post", **style(m))
        if key == "pcc":
            lo, hi = ax.get_ylim()
            for cap in (imp, -exp):                                      # only the capacities close to the range of the day
                if lo - 0.25 * (hi - lo) <= scale * cap <= hi + 0.25 * (hi - lo):
                    ax.axhline(scale * cap, **LIMIT_STYLE)
        if key != "soc":
            if ax.get_ylim()[0] < 0:
                ax.axhline(0, color=ZERO, lw=0.5, zorder=0.5)
        else:
            ax.set_ylim(0, 100)
        ax.set_ylabel(label)
        figs[key] = fig
    for key, fig in figs.items():
        time_axis(fig.axes[0])
        save(fig, name and f"{name}_{key}", crop=False)
    handles = [Line2D([], [], **style(m)) for m in methods] + [Line2D([], [], **LIMIT_STYLE)]
    figs["legend"] = save_legend(handles, list(methods) + ["PCC capacity"], name and f"{name}_legend")
    return figs
