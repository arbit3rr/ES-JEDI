"""Method figures of JEDI (vector PDF at print size, IEEE single column): the architecture of the interface and the
deployment on training and unseen clusters.

    python -m utils.schematics          ->  paper/figures/method/architecture.pdf, deployment.pdf
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle, Circle

plt.rcParams.update({"font.family": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42})

W = 3.5                                        # inches, all coordinates are inches
LEARN, LEARN_BG = "#3F3A9E", "#EEEDFA"         # learned and shared
PHYS, PHYS_BG = "#0B6E58", "#E4F3EE"           # computed per cluster
INK, GREY = "#1E1E1E", "#5C5C5C"
HERE = Path(__file__).resolve().parents[1] / "paper" / "figures" / "method"


def canvas(h):
    fig = plt.figure(figsize=(W, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, h))
    ax.axis("off")
    return fig, ax


def save(fig, name):
    HERE.mkdir(parents=True, exist_ok=True)
    fig.savefig(HERE / f"{name}.pdf")
    plt.close(fig)


def text(ax, x, y, s, size=8, color=INK, **k):
    ax.text(x, y, s, fontsize=size, color=color, ha="center", va="center", zorder=9, **k)


def box(ax, x, y, w, h, ec, fc, lw=1.0, ls="-", z=3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))


def arrow(ax, p, q, color=INK):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=3.2,head_width=1.5", mutation_scale=1,
                                 color=color, lw=0.9, shrinkA=0, shrinkB=0, zorder=5, joinstyle="miter"))


def polygon(ax, pts):
    ax.add_patch(Polygon(pts, ec=PHYS, fc=PHYS_BG, lw=1.0, zorder=3, joinstyle="round"))


def matrix(ax, xc, yc, rows, cols, cell, base, seed):
    a = np.random.default_rng(seed).uniform(0.12, 0.85, (rows, cols))
    x0, y0 = xc - cols * cell / 2, yc - rows * cell / 2
    for i in range(rows):
        for j in range(cols):
            ax.add_patch(Rectangle((x0 + j * cell, y0 + i * cell), cell, cell, ec="white", lw=0.5, zorder=4,
                                   fc=1 - a[i, j] * (1 - np.array(to_rgb(base)))))
    ax.add_patch(Rectangle((x0, y0), cols * cell, rows * cell, fc="none", ec=base, lw=0.8, zorder=5))


def architecture():
    fig, ax = canvas(1.62)
    y, ytop = 0.98, 1.51

    # cluster-sized signals at both ends
    matrix(ax, 0.22, y, 7, 1, 0.1, GREY, 3)
    text(ax, 0.22, ytop, "State")
    text(ax, 0.22, y - 0.45, "$y$", 9)
    matrix(ax, 3.24, y, 5, 1, 0.1, GREY, 8)
    text(ax, 3.24, ytop, "Action")
    text(ax, 3.24, y - 0.45, "$a$", 9)

    # encoder, policy, decoder
    polygon(ax, [(0.50, y - .40), (0.50, y + .40), (1.00, y + .24), (1.00, y - .24)])
    polygon(ax, [(2.96, y - .40), (2.96, y + .40), (2.46, y + .24), (2.46, y - .24)])
    box(ax, 1.36, y - .24, 0.74, 0.48, LEARN, LEARN_BG, 1.2)
    text(ax, 0.75, y, "$E_c$", 11, PHYS)
    text(ax, 2.71, y, "$D_c$", 11, PHYS)
    text(ax, 1.73, y - 0.09, r"$\pi_\theta$", 12, LEARN)
    text(ax, 1.73, y + 0.11, "Shared policy", 8, LEARN, weight="bold")
    text(ax, 0.75, ytop, "Encoder", color=PHYS, weight="bold")
    text(ax, 2.71, ytop, "Decoder", color=PHYS, weight="bold")

    # signal flow
    for p, q in ((0.28, 0.49), (1.00, 1.35), (2.10, 2.45), (2.96, 3.18)):
        arrow(ax, (p, y), (q, y))
    text(ax, 1.17, y + .10, "$z$", 9, LEARN)
    text(ax, 2.27, y + .11, r"$\hat{p}$", 9, LEARN)

    # context shared by all clusters: prices, forecasts, time, state of charge, economic plan
    text(ax, 1.73, ytop, "Context $w$", 8, GREY)
    arrow(ax, (1.73, ytop - 0.08), (1.73, y + 0.245), GREY)

    # Jacobian feeding both interfaces
    yj = 0.22
    matrix(ax, 1.42, yj, 4, 4, 0.075, PHYS, 1)
    ax.text(1.65, yj, r"Jacobian $J_c$", fontsize=8, color=PHYS, ha="left", va="center", weight="bold")
    for x, x0 in ((0.75, 1.21), (2.71, 2.25)):
        ax.plot([x0, x], [yj, yj], color=PHYS, lw=0.9, zorder=4)
        arrow(ax, (x, yj), (x, y - .33), PHYS)
    save(fig, "architecture")


# ---- single-line diagrams (IEEE test-system style), relative to the lower left corner of a box ------
#   bus: (x1, x2, y)    line: [(x, y), ...]    gen, load: (x, y, direction) on a bus, +1 up, -1 down
#   trafo: (x, y) on a vertical line
CLUSTERS = [
    ("Cluster 1", dict(                                               # radial feeder
        bus=[(.07, .29, .60), (.39, .61, .60), (.71, .93, .60), (.71, .93, .26), (.39, .61, .26), (.07, .29, .26)],
        line=[[(.25, .60), (.25, .53), (.43, .53), (.43, .60)], [(.57, .60), (.57, .53), (.75, .53), (.75, .60)],
              [(.86, .60), (.86, .26)],
              [(.75, .26), (.75, .19), (.57, .19), (.57, .26)], [(.43, .26), (.43, .19), (.25, .19), (.25, .26)]],
        gen=[(.15, .60, 1)], trafo=[(.86, .43)],
        load=[(.50, .60, 1), (.82, .60, 1), (.50, .26, -1), (.14, .26, -1), (.86, .26, -1)])),
    ("Cluster 2", dict(                                               # tree
        bus=[(.34, .66, .61), (.07, .41, .40), (.61, .93, .40), (.06, .24, .17), (.32, .50, .17), (.66, .88, .17)],
        line=[[(.40, .61), (.40, .51), (.24, .51), (.24, .40)], [(.60, .61), (.60, .51), (.77, .51), (.77, .40)],
              [(.14, .40), (.14, .17)], [(.36, .40), (.36, .17)], [(.77, .40), (.77, .17)]],
        gen=[(.50, .61, 1)], trafo=[(.77, .285)],
        load=[(.12, .40, 1), (.88, .40, 1), (.15, .17, -1), (.42, .17, -1), (.77, .17, -1)])),
    ("New cluster", dict(                                             # meshed
        bus=[(.07, .37, .61), (.60, .93, .61), (.06, .36, .36), (.62, .94, .36), (.36, .64, .15)],
        line=[[(.33, .61), (.33, .55), (.64, .55), (.64, .61)], [(.13, .61), (.13, .36)], [(.86, .61), (.86, .36)],
              [(.26, .61), (.26, .52), (.68, .43), (.68, .36)], [(.31, .36), (.31, .29), (.67, .29), (.67, .36)],
              [(.22, .36), (.22, .22), (.41, .22), (.41, .15)], [(.77, .36), (.77, .22), (.59, .22), (.59, .15)]],
        gen=[(.18, .61, 1), (.82, .61, 1)], trafo=[(.86, .485)],
        load=[(.69, .61, 1), (.12, .36, -1), (.88, .36, -1), (.50, .15, -1)])),
]


def single_line(ax, x0, y0, bus, line, gen, trafo, load):
    o = np.array([x0, y0])
    wire = dict(color=INK, lw=0.6, zorder=5, solid_capstyle="butt", solid_joinstyle="miter")
    for pts in line:
        ax.plot(*(np.array(pts) + o).T, **wire)
    for x, y, d in load:
        x, y = o + (x, y)
        ax.plot([x, x], [y, y + .07 * d], **wire)
        ax.add_patch(Polygon([(x - .019, y + .045 * d), (x + .019, y + .045 * d), (x, y + .098 * d)], fc=INK, ec="none", zorder=6))
    for x, y in trafo:
        x, y = o + (x, y)
        for fc, z in (("white", 6), ("none", 7)):                     # mask the line, then both outlines
            for dy in (-.021, .021):
                ax.add_patch(Circle((x, y + dy), 0.034, fc=fc, ec=INK if z == 7 else "none", lw=0.6, zorder=z))
    for x, y, d in gen:
        x, y = o + (x, y)
        ax.plot([x, x], [y, y + .06 * d], **wire)
        ax.add_patch(Circle((x, y + .115 * d), 0.055, fc="white", ec=INK, lw=0.7, zorder=6))
        t = np.linspace(-1, 1, 40)
        ax.plot(x + .032 * t, y + .115 * d - .017 * np.sin(-np.pi * t), color=INK, lw=0.7, zorder=7)
    for x1, x2, y in bus:
        ax.plot([x0 + x1, x0 + x2], [y0 + y] * 2, color=INK, lw=1.7, zorder=8, solid_capstyle="butt")


def deployment():
    fig, ax = canvas(2.56)
    cw, xs = 1.0, [0.09, 1.20, 2.41]
    y_pol, y_int, y_grid = 1.98, 1.32, 0.10
    hi, hg = 0.32, 0.98

    for x, w, fc, s in ((0.03, 2.23, "#F4F4F4", "Training"), (2.35, 1.12, "#FBF1DF", "Zero-shot")):
        box(ax, x, 0.04, w, 2.32, "none", fc, z=0)
        text(ax, x + w / 2, 2.46, s, 8.5, weight="bold")
    box(ax, xs[0], y_pol, xs[-1] + cw - xs[0], 0.30, LEARN, LEARN_BG, 1.2)
    text(ax, W / 2, y_pol + .15, r"Shared policy $\pi_\theta$", 9, LEARN, weight="bold")

    for i, (x, (name, diagram)) in enumerate(zip(xs, CLUSTERS), 1):
        for xc, s, up in ((x + .25, f"$E_{i}$", True), (x + cw - .25, f"$D_{i}$", False)):
            polygon(ax, [(xc - .22, y_int), (xc + .22, y_int), (xc + .14, y_int + hi), (xc - .14, y_int + hi)])
            text(ax, xc, y_int + hi / 2, s, 9, PHYS)
            for lo, hi_, col in ((y_int + hi, y_pol, LEARN), (y_grid + hg, y_int, INK)):
                arrow(ax, (xc, lo if up else hi_), (xc, hi_ if up else lo), col)
        ax.add_patch(Rectangle((x, y_grid), cw, hg, ec=INK, fc="white", lw=0.9, zorder=3,
                               ls="--" if i == 3 else "-", joinstyle="miter"))
        text(ax, x + cw / 2, y_grid + hg - .10, name, 8, weight="bold")
        single_line(ax, x, y_grid, **diagram)
    save(fig, "deployment")


if __name__ == "__main__":
    architecture()
    deployment()
