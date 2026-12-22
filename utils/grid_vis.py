"""Single-line diagrams of the clusters: the longest feeder runs to the right of the PCC, the laterals are packed into the rows above
and below it. Busbars are short vertical bars, branches are orthogonal, and the tie lines are only drawn if they are closed, i.e., in the meshed variants; the devices are drawn as icons (PV unit
above and BESS above or below its busbar), scaled to the size of the grid. The busbars can show a value, e.g. the voltage pattern
of a grid mode. All coordinates are in inches."""
import sys
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

from utils.vis_tool import AMBER, DOUBLE, GROUP_FILLS, INK, LEARN, PHYS, save

DIVERGING = LinearSegmentedColormap.from_list("div", ["#3F3A9E", "#A9A6DC", "#F1F1F1", "#E9BE74", "#B87400"])
BESS_COLOR, PV_COLOR, LINE_COLOR, TIE_COLOR = LEARN, AMBER, "#5C5C5C", PHYS
RISER = 0.42                   # position of the vertical part of a branch, as a share of the distance between two busbars


# ---------------------------------------------------------------------------------------------------------------- layout
def spanning_tree(cl, reference=None):
    """Parent of each bus and the branches of a spanning tree (BFS from the PCC). reference: a cluster on the same buses (e.g. the
    radial variant of a meshed cluster) whose branches are preferred, so that both are drawn alike."""
    rank, prefer = np.arange(cl.N), set(range(cl.L))
    if reference is not None:
        index = {int(b): n for n, b in enumerate(reference.pp_bus)}
        rank = np.array([index.get(int(b), reference.N + n) for n, b in enumerate(cl.pp_bus)])
        edges = {frozenset((int(reference.pp_bus[a]), int(reference.pp_bus[b]))) for a, b in zip(reference.f, reference.t)}
        prefer = {l for l, (a, b) in enumerate(zip(cl.f, cl.t)) if frozenset((int(cl.pp_bus[a]), int(cl.pp_bus[b]))) in edges}
    adj = [[] for _ in range(cl.N)]
    for l, (a, b) in enumerate(zip(cl.f, cl.t)):
        adj[a].append((rank[b], b, l))
        adj[b].append((rank[a], a, l))
    parent, depth, tree = {0: None}, {0: 0}, set()
    for allowed in (prefer, set(range(cl.L))):                      # the preferred branches first, then all
        queue = deque(sorted(parent, key=lambda n: depth[n]))
        while queue:
            n = queue.popleft()
            for _, m, l in sorted(adj[n]):
                if m not in parent and l in allowed:
                    parent[m], depth[m] = n, depth[n] + 1
                    tree.add(l)
                    queue.append(m)
    return parent, tree


def feeder_layout(cl, reference=None):
    """Column and row of each bus (dict n -> (x, row)), the parent of each drawn bus, the bus at which each bus is drawn and the
    branches outside the tree. In low-voltage grids the houses (the leaves) are drawn at their feeder bus."""
    parent, tree = spanning_tree(cl, reference)
    children = {n: [] for n in parent}
    for n, p in parent.items():
        if p is not None:
            children[p].append(n)
    at = {n: n for n in parent}
    leaves = [n for n in parent if not children[n]]
    if len(leaves) > 0.4 * cl.N:                                    # houses
        for n in leaves:
            if parent[n] != 0:
                at[n] = parent[n]
                children[parent[n]].remove(n)
        children = {n: c for n, c in children.items() if at[n] == n}
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    length = {}

    def measure(n):
        length[n] = 1 + max((measure(c) for c in children[n]), default=0)
        return length[n]

    measure(0)
    pos, used = {}, {}                                              # used: row -> occupied intervals

    def free(row, lo, hi):
        return all(hi < a or lo > b for a, b in used.get(row, []))

    def passes(row, x):
        """Whether a vertical line at x crosses the row without crossing a feeder (feeders that start at x are joined)."""
        return all(x < a + 0.05 or x > b for a, b in used.get(row, []))

    def path(n, x, row, away):
        """Place the longest path from n in the row, then the laterals of its buses, from its end to its start."""
        nodes = [n]
        while children[nodes[-1]]:
            nodes.append(max(children[nodes[-1]], key=lambda c: length[c]))
        for i, m in enumerate(nodes):
            pos[m] = (x + i, row)
        used.setdefault(row, []).append((x - 1 + RISER, x + len(nodes) - 1 + 0.4))
        for i in range(len(nodes) - 1, -1, -1):
            for c in sorted((c for c in children[nodes[i]] if c not in pos), key=lambda c: length[c]):
                x1, up = x + i, x + i + RISER
                for step in range(1, 200):
                    options = [row + s * step for s in ((away, -away) if away else (1, -1))]
                    options.sort(key=lambda r: sum(len(v) for k, v in used.items() if np.sign(k - row) == np.sign(r - row)) if not away else 0)
                    ok = [r for r in options if free(r, up - 0.1, x1 + length[c] + 0.4)
                          and all(passes(q, up) for q in range(min(r, row) + 1, max(r, row)))]
                    if ok:
                        path(c, x1 + 1, ok[0], int(np.sign(ok[0] - row)))
                        break

    path(0, 0, 0, 0)
    return pos, {n: parent[n] for n in pos}, at, [l for l in range(cl.L) if l not in tree]


# ----------------------------------------------------------------------------------------------------------------- icons
def _battery(ax, x, y0, d, w, color=BESS_COLOR):
    """Battery of the width w on a stub above (d = 1) or below (d = -1) y0."""
    h, stub = 0.52 * w, 0.18 * w
    yc = y0 + d * (stub + h / 2)
    ax.plot([x, x], [y0, y0 + d * stub], color=INK, lw=0.5, zorder=3, solid_capstyle="butt")
    ax.add_patch(FancyBboxPatch((x - w / 2, yc - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={0.14 * h}", fc="white",
                                ec=color, lw=0.6, zorder=6))
    ax.add_patch(Rectangle((x + w / 2, yc - 0.2 * h), 0.09 * w, 0.4 * h, fc=color, lw=0, zorder=6))
    pad = 0.16 * h
    ax.add_patch(Rectangle((x - w / 2 + pad, yc - h / 2 + pad), 0.64 * (w - 2 * pad), h - 2 * pad, fc=color, lw=0, zorder=7))


def _pv(ax, x, y0, w, color=PV_COLOR):
    """PV panel in perspective of the width w on a stub above y0; the cells are only drawn if the icon is large enough."""
    h, slant, stub = 0.52 * w, 0.2 * w, 0.18 * w
    ax.plot([x, x], [y0, y0 + stub], color=INK, lw=0.5, zorder=3, solid_capstyle="butt")
    bl = np.array([x - w / 2 - slant / 2, y0 + stub])
    ex, ey = np.array([w, 0.0]), np.array([slant, h])
    detail = w > 0.08
    ax.add_patch(Polygon([bl, bl + ex, bl + ex + ey, bl + ey], fc="white" if detail else color, ec=color,
                         lw=0.6 if detail else 0, joinstyle="miter", zorder=6))
    if detail:
        for f in (0.25, 0.5, 0.75):
            ax.plot(*np.array([bl + f * ex, bl + f * ex + ey]).T, color=color, lw=0.4, zorder=7)
        ax.plot(*np.array([bl + 0.5 * ey, bl + ex + 0.5 * ey]).T, color=color, lw=0.4, zorder=7)


def _load(ax, x, y0, size):
    ax.plot([x, x], [y0, y0 - 0.6 * size], color=LINE_COLOR, lw=0.6, zorder=3, solid_capstyle="butt")
    ax.add_patch(Polygon([(x - 0.42 * size, y0 - 0.45 * size), (x + 0.42 * size, y0 - 0.45 * size), (x, y0 - 1.15 * size)],
                         fc=LINE_COLOR, lw=0, zorder=4))


def _transformer(ax, x, y, r=0.035):
    """Two-winding transformer to the left of (x, y), the connection to the upstream grid; returns its left end."""
    ax.plot([x - 0.8 * r, x], [y, y], color=INK, lw=0.7, zorder=3)
    for xc in (x - 1.8 * r, x - 3.1 * r):
        ax.add_patch(Circle((xc, y), r, fc="none", ec=INK, lw=0.7, zorder=4))
    ax.plot([x - 5.2 * r, x - 4.1 * r], [y, y], color=INK, lw=0.7, zorder=3)
    return x - 5.2 * r


# -------------------------------------------------------------------------------------------------------------- diagrams
def draw_cluster(cl, ax, box, reference=None, values=None, devices=True, dx_max=0.24):
    """Draw a cluster into the box (x0, y0, width, height) of ax, whose data coordinates are inches. values (N,): color of each
    busbar (diverging around zero, -1 to 1)."""
    x0, y0, w, h = box
    pos, parent, at, ties = feeder_layout(cl, reference)
    X = np.array([p[0] for p in pos.values()])
    R = np.array([p[1] for p in pos.values()])
    lead = 0.2
    dx = min(dx_max, (w - lead - 0.06) / max(X.max(), 1))
    rows = R.max() - R.min()
    dy = min(0.42 if ties else 0.32, (h - 0.27) / max(rows, 1))
    detail = cl.N <= 33                                              # small grids: with the loads
    bar = min(0.10, 0.42 * dy)
    size = min(0.125, (dy - bar - 0.012) / 1.4, (0.95 if detail else 2.4) * dx)            # an icon above and one below fit between two rows
    pv_w = min(size, 0.82 * dx)
    yc = y0 + h / 2 + (R.max() + R.min()) / 2 * dy
    xs = x0 + lead + (w - lead - 0.06 - dx * X.max()) / 2
    xy = {n: np.array([xs + p[0] * dx, yc - p[1] * dy]) for n, p in pos.items()}
    lw = 0.8 if detail else 0.65

    for n, p in parent.items():
        if p is None:
            continue
        a, b = xy[p], xy[n]
        if abs(a[1] - b[1]) < 1e-9:
            route = np.array([a, b])
        else:
            ya = a[1] + np.sign(b[1] - a[1]) * 0.3 * bar
            route = np.array([(a[0], ya), (a[0] + RISER * dx, ya), (a[0] + RISER * dx, b[1]), b])
        ax.plot(*route.T, color=LINE_COLOR, lw=lw, zorder=2, solid_joinstyle="miter", solid_capstyle="butt")
    for i, l in enumerate(ties):                                     # closed tie lines: from bar end to bar end
        a, b = sorted((xy[at[cl.f[l]]], xy[at[cl.t[l]]]), key=lambda q: -q[1])
        same = a[1] - b[1] < 1e-9                                    # same row: an arch above it
        ym = a[1] + 0.5 * dy if same else b[1] + (0.5 + 0.1 * (i % 3 - 1)) * dy
        s = 1 if b[0] > a[0] else -1
        ya, yb = a[1] + (0.3 if same else -0.3) * bar, b[1] + 0.3 * bar
        part = 0.3 + 0.1 * (i % 5)                                   # each tie line at its own position between two columns
        xa, xb = a[0] + part * s * dx, b[0] - part * s * dx
        if abs(b[0] - a[0]) < 1.1 * dx:                              # neighboring columns: one vertical part
            xb = xa
        route = [a * [1, 0] + [0, ya], (xa, ya), (xa, ym), (xb, ym), (xb, yb), b * [1, 0] + [0, yb]]
        ax.plot(*np.array(route).T, color=TIE_COLOR, lw=lw, zorder=1.5, solid_joinstyle="miter")
    left = _transformer(ax, *xy[0])
    norm = TwoSlopeNorm(0, -1, 1)
    thick = 0.028 if detail else max(0.016, min(0.028, 0.36 * dx))
    for n, (x, y) in xy.items():
        color = INK if values is None else DIVERGING(norm(values[n]))
        ax.add_patch(Rectangle((x - thick / 2, y - bar / 2), thick, bar, fc=color, ec=INK if values is not None else "none",
                               lw=0.25 if values is not None else 0, zorder=5))
    if devices:
        pv = {at[b] for b in cl.pv_bus}
        bess = {at[b] for b in cl.bess_bus}
        for n in pv:
            _pv(ax, xy[n][0], xy[n][1] + bar / 2, pv_w)
        for n in bess:
            above = n not in pv
            _battery(ax, xy[n][0], xy[n][1] + (bar if above else -bar) / 2, 1 if above else -1, size)
        if detail:
            for n in {at[b] for b in cl.load_bus} - (bess & pv):
                _load(ax, xy[n][0], xy[n][1] - bar / 2, 0.05)
    return xy, left


def _legend(ax, x, y, step=0.165):
    """Legend of the symbols, one per row from (x, y) downwards."""
    entries = [("PCC", lambda yy: _transformer(ax, x + 0.09, yy)),
               ("Busbar", lambda yy: ax.add_patch(Rectangle((x - 0.014, yy - 0.05), 0.028, 0.1, fc=INK, lw=0))),
               ("BESS", lambda yy: _battery(ax, x, yy - 0.06, 1, 0.135)), ("PV unit", lambda yy: _pv(ax, x, yy - 0.06, 0.135)),
               ("Load", lambda yy: _load(ax, x, yy + 0.035, 0.055)),
               ("Closed tie line", lambda yy: ax.plot([x - 0.09, x + 0.09], [yy, yy], color=TIE_COLOR, lw=0.8))]
    for i, (label, draw) in enumerate(entries):
        yy = y - i * step
        draw(yy)
        ax.text(x + 0.17, yy, label, ha="left", va="center", fontsize="x-small", color=INK)


def plot_clusters(clusters, name=None):
    """The training clusters and the unseen clusters on the background of their group (dict name -> Cluster)."""
    W, pad, title = DOUBLE, 0.05, 0.17
    layout = [("training", [("CIGRE MV", 0.0, 1.70), ("IEEE 33", 1.70, 2.45), ("Oberrhein A", 4.15, 2.96)], 1.08),
              ("training", [("Kerber rural", 0.0, 2.65), ("Village", 2.65, 2.95), (None, 5.75, 1.36)], 1.16),
              ("unseen", [("CIGRE MV meshed", 0.0, 1.25), ("IEEE 33 meshed", 1.25, 2.05), ("Oberrhein B", 3.30, 2.20),
                          ("Kerber village", 5.50, 1.62)], 1.42)]
    head, gap = 0.2, 0.07
    H = sum(r[2] for r in layout) + 2 * head + gap
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    y = H
    for group, label in (("training", "Training clusters"), ("unseen", "Unseen clusters")):
        block = [r for r in layout if r[0] == group]
        height = sum(r[2] for r in block)
        ax.text(W / 2, y - head / 2, label, ha="center", va="center", fontsize="small", fontweight="bold", color=INK)
        ax.add_patch(FancyBboxPatch((0.01, y - head - height), W - 0.02, height, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=GROUP_FILLS[group], lw=0, zorder=0))
        y -= head
        for _, cells, h in block:
            for nm, x, w in cells:
                if nm is None:
                    _legend(ax, x + 0.12, y - 0.14)
                    continue
                reference = clusters.get(nm.replace(" meshed", "")) if nm.endswith(" meshed") else None
                ax.text(x + w / 2, y - title / 2 - 0.02, nm, ha="center", va="center", fontsize="x-small", color=INK)
                draw_cluster(clusters[nm], ax, (x + pad, y - h + 0.03, w - 2 * pad, h - title - 0.05), reference)
            y -= h
        y -= gap
    save(fig, name, crop=False)
    return fig


def plot_modes(cl, itf, name=None, modes=(0, 1, 2)):
    """Voltage pattern of the aggregate channel and of the grid modes (color of the busbars, normalized per channel), one panel per
    channel, and the color bar. Returns the figures."""
    patterns = np.c_[itf.phi0, itf.Phi][:cl.N - 1]                                      # voltage rows
    keys = ["aggregate"] + [f"mode_{i}" for i in range(1, itf.k + 1)]
    figs, (w, h) = {}, (2.3, 0.85)
    for m in modes:
        v = np.r_[0.0, patterns[:, m]]
        fig = plt.figure(figsize=(w, h))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, w), ylim=(0, h))
        ax.axis("off")
        draw_cluster(cl, ax, (0, 0, w, h), values=v / (np.abs(v).max() or 1), devices=False)
        save(fig, name and f"{name}_{keys[m]}", crop=False)
        figs[keys[m]] = fig
    fig = plt.figure(figsize=(1.9, 0.3))
    ax = fig.add_axes([0.03, 0.62, 0.94, 0.3])
    bar = fig.colorbar(ScalarMappable(TwoSlopeNorm(0, -1, 1), DIVERGING), cax=ax, orientation="horizontal", ticks=[-1, 0, 1])
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=1.5, labelsize="x-small")
    save(fig, name and f"{name}_colorbar")
    figs["colorbar"] = fig
    return figs
