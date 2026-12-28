"""Figure 2. Backbone, a two-branch temporal sampler and the interval rule.

Panel a uses the archived input and model outputs. Panels b and c are
calculation diagrams. Arrows and interval widths therein are schematic.
The independent recorded S example in s_episode is used by Figure S2 only.
"""

import json
import os

import numpy as np
from bias import audit_trace
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle
from picker.readout import interval_peaks
from style import (
    BLACK,
    BLUE,
    DARK,
    FIELD,
    GREEN,
    Figure,
    dots,
    load,
    read,
)


def s_episode():
    ep = read("episode_example.json")
    p = np.array(ep["values"], dtype=np.float32)
    idx = np.arange(len(p)) + ep["first_sample"]
    active = idx[p > np.float32(0.3)]
    assert ep["channel"] == 3 and ep["phase"] == "S" and ep["source"] == 11707188
    assert len(active) == 73 and np.array_equal(active, np.arange(2160, 2233))
    assert np.array_equal(interval_peaks(p) + idx[0], [2199])
    peaks = ep["peaks"]
    assert peaks == [2186, 2199] and all(
        p[k - idx[0]] == p[k - idx[0] - 10 : k - idx[0] + 11].max() for k in peaks
    )
    return idx, p, peaks


# Diagram coordinates are in points, with y increasing towards the bottom.
def coord(u, y0, height):
    d = u.ax(0, y0, 518.4, height)
    d.set(xlim=(0, 518.4), ylim=(y0 + height, y0))
    d.axis("off")
    return d


def arrow(a, p, q, color=BLACK, lw=0.95, size=6.1, **kw):
    a.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=size,
            connectionstyle="arc3",
            color=color,
            lw=lw,
            shrinkA=0,
            shrinkB=0,
            clip_on=False,
            **kw,
        )
    )


def line(a, p, q, color=BLACK, lw=0.90, **kw):
    a.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, clip_on=False, **kw)


def poly(a, xy, face, edge, lw=0.53):
    a.add_patch(
        Polygon(
            xy, closed=True, facecolor=face, edgecolor=edge, lw=lw, joinstyle="miter", clip_on=False
        )
    )


def read_example():
    """Check stage dimensions and calculate picks on the native 100 Hz trace."""
    f = load("feature_query")
    meta = json.loads(str(f["metadata"]))
    fp = load("feature_probabilities")["probabilities"]
    assert fp.shape == (2, 256, 128) and (fp >= 0).all() and (fp <= 1).all()
    assert meta["crop_start"] == [0, 3293] and meta["crop_shape"] == [2048, 1024]
    assert meta["channel"] == 3805
    curves = f["time_probabilities"][1:]
    picked = [interval_peaks(row).tolist() for row in curves]
    assert picked == [[903], [1680]]
    keys = ["E1", "E2", "E3", "E4", "E5", "D4", "D3", "D2", "D1"]
    sizes = [
        (512, 256),
        (128, 64),
        (32, 16),
        (8, 4),
        (2, 1),
        (8, 4),
        (32, 16),
        (128, 64),
        (512, 256),
    ]
    assert all(f[k].shape == hw for k, hw in zip(keys, sizes))
    return f["wave"], fp, np.array(picked).ravel() / 100


def fields(u, xy):
    """Plot archived fields. The output image uses 8 by 8 block means for display only."""
    x1, x2, w, y, h = xy
    wave, probs, tt = read_example()
    limit = float(np.quantile(np.abs(wave), 0.975))
    ext = (0, 20.48, 3292.5, 4316.5)
    inp = u.ax(x1, y, w, h)
    inp.imshow(
        wave.T,
        aspect="auto",
        origin="lower",
        extent=ext,
        cmap=FIELD,
        interpolation="bilinear",
        vmin=-limit,
        vmax=limit,
    )
    inp.set(
        xticks=[0, 10, 20], xlabel="Time (s)", ylabel="Fibre channel", yticks=[3400, 3805, 4200]
    )
    inp.yaxis.labelpad = 0.75
    inp.tick_params(labelsize=8.6, pad=2.1)
    inp.axhline(3805, color="#252525", ls=(0, (3.5, 2.6)), lw=0.65)
    inp.set_title("DAS input", fontsize=10.3)
    out = u.ax(x2, y, w, h)
    # Superimpose two model probability fields against a white background.
    rgb = np.ones((*probs.shape[1:], 3))
    for i, c in enumerate([GREEN, BLUE]):
        rgb -= probs[i, :, :, None] * (1 - np.array(to_rgb(c), float))
    out.imshow(
        np.clip(rgb.transpose(1, 0, 2), 0, 1),
        extent=ext,
        origin="lower",
        interpolation="bilinear",
        aspect="auto",
    )
    out.set(xticks=[0, 10, 20], xlabel="Time (s)", yticks=[3400, 3805, 4200])
    out.tick_params(labelsize=8.6, pad=2.1, left=False, labelleft=False)
    out.set_title("P/S probabilities", fontsize=9.65)
    out.text(0.19, 0.407, "3805", ha="center", va="center", transform=out.transAxes, fontsize=8.4)
    out.axhline(3805, color="#363636", ls=(0, (3.5, 2.6)), lw=0.70)
    for j, (lab, col) in enumerate([("P", GREEN), ("S", BLUE)]):
        out.text(
            [5.4, 13.2][j],
            4150,
            lab,
            color=col,
            ha="center",
            va="center",
            fontsize=9.4,
            weight="bold",
        )
        out.plot(
            tt[j], 3805, marker="o", color=col, ms=5.7, mew=0.8, mec="white", ls="none", zorder=5
        )
    return tt


def slab(a, x, y, i, kind, compact=False):
    """Use schematic heights to indicate resolution. Exact channel widths are labelled."""
    if compact:
        h = [42, 30, 22, 16, 11.5][i]
        w = [12.6, 12.8, 13.2, 13.6, 15][i]
        d = [3.1, 3.5, 4, 4.4, 4.8][i]
    else:
        h = [63, 49, 36, 25, 17][i]
        w = [13, 13.5, 14, 14.5, 15][i]
        d = [3.2, 3.85, 4.3, 4.75, 5.2][i]
    rise = [3.5, 3.2, 2.85, 2.6, 2.35][i]
    border, face, edge, top = (
        ("#254e76", "#a6c8eb", "#618cb9", "#d9e9f8")
        if kind == "en"
        else ("#364e78", "#aebde5", "#6c81b8", "#e1e6f6")
    )
    x0 = x - (w + d) / 2
    y0 = y - (h - rise) / 2
    poly(
        a, [(x0, y0), (x0 + d, y0 - rise), (x0 + w + d, y0 - rise), (x0 + w, y0)], top, border, 0.57
    )
    poly(
        a,
        [(x0 + w, y0), (x0 + w + d, y0 - rise), (x0 + w + d, y0 - rise + h), (x0 + w, y0 + h)],
        edge,
        border,
        0.57,
    )
    poly(a, [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], face, border, 0.57)
    for k in range(1, i + 1):
        sx = w + x0 + k * d / (i + 1)
        sy = y0 - k * rise / (i + 1)
        line(a, (sx, sy), (sx, sy + h), top, 0.34, solid_capstyle="butt")
    return (w + d) * 0.5, (h + rise) * 0.5


def four_heads(a, x, y, compact=False):
    # Use the actual neighbouring read times, including the fixed centre.
    z, _ = audit_trace()
    x0, off, dy, step, sx, sy = (
        (x - 13.5, 11, 25.7, 4.55, 2.4, 1.65) if compact else (x - 13, 18, 40.2, 7.2, 2.2, 1.42)
    )
    for j in [3, 2, 1, 0]:
        a.add_patch(
            Rectangle(
                (x0 + sx * j, y - off - sy * j),
                19.8,
                dy,
                fc=["#f6fcf8", "#bedfce", "#9bcdb0", "#78be99"][j],
                ec="#006239",
                lw=0.65,
            )
        )
    px = x0 + (z["times"][0] - 8.38) / 1.95 * 19.8
    yy = y + 2 + np.arange(2, -3, -1) * step
    line(
        a, (px[2], y - off + 1.5), (px[2], y - off + dy - 1.5), "#6e9779", 0.55, ls=(0, (1.6, 1.7))
    )
    for i in range(5):
        if i != 2:
            line(a, (px[2], yy[i]), (px[i], yy[i]), "#7e9887", 0.55)
            dots(a, px[i], yy[i], c=GREEN, s=2.30)
        else:
            dots(a, px[2], yy[2], c=BLACK, s=2.6, key="s")
    return (13.5, 16) if compact else (13.0, 22.26)


def architecture_horizontal(u):
    u.tag(4, 10, "a")
    a = coord(u, 0, 193.68)
    tt = fields(u, (40, 429.5, 71, 49, 74))
    u.txt(30, 11, "PhaseNet-DAS", 11.05, ha="left")
    u.txt(465, 11, "KKFLS  11707188", 9.0, c=DARK)

    enc = [
        (130, 84, "E1", 16, 0),
        (160, 92, "E2", 32, 1),
        (194, 92, "", 32, 1),
        (231, 102, "E3", 64, 2),
        (261, 110, "E4", 128, 3),
        (291, 119, "E5", 256, 4),
    ]
    dec = [
        (321, 110, "D4", 128, 3),
        (351, 102, "D3", 64, 2),
        (381, 92, "D2", 32, 1),
        (411, 84, "D1", 16, 0),
    ]
    nodes = enc + dec
    rects = []
    for j, (x, y, k, n, d) in enumerate(nodes):
        if j == 2:
            rects.append(four_heads(a, x, y))
            u.txt(x, 138.65, "E2′", 9.35, c=GREEN)
            u.txt(x, 151, "32", 8.75, c=GREEN)
            u.txt(176.8, 43, "Sampling (b)", 9.15, c=GREEN)
            u.txt(176.8, 56, "4 heads", 8.7, c=GREEN)
            continue
        r = slab(a, x, y, d, "en" if j < 6 else "de")
        rects.append(r)
        u.txt(x, 138.65, k, 9.35)
        u.txt(x, 151, str(n), 8.75, c=DARK)
    arrow(a, (112.4, 86), (120.4, 86))
    arrow(a, (420.4, 86), (428.3, 86))
    for j in range(9):
        x, y, *_ = nodes[j]
        xx, yy, *_ = nodes[j + 1]
        center = (y + yy) / 2
        left = x + rects[j][0] + 1.6
        right = xx - rects[j + 1][0] - 1.6
        arrow(
            a, (left, center), (right, center), GREEN if j in (1, 2) else BLACK, lw=0.96, size=5.35
        )
    for j, q, high in [(0, 9, 11), (2, 8, 32), (3, 7, 50), (4, 6, 68)]:
        x, y, *_ = nodes[j]
        xx, yy, *_ = nodes[q]
        clr = GREEN if j == 2 else "#74818b"
        lw = 1.05 if j == 2 else 0.83
        y1 = y - rects[j][1] - 2.2
        y2 = yy - rects[q][1] - 1.85
        if j == 2:
            x, y1 = 212.15, 97
            dots(a, x, y1, c=GREEN, s=3.05)

        a.plot(
            [x, x, xx],
            [y1, high, high],
            color=clr,
            lw=lw,
            solid_joinstyle="miter",
            solid_capstyle="butt",
        )
        arrow(a, (xx, high), (xx, y2), clr, lw=lw, size=5.35)
    u.txt(
        270, 11, "Skip connections", 9.15, c=DARK, bbox={"fc": "white", "ec": "none", "pad": 2.25}
    )
    u.txt(297, 32, "E2′ to D2", 9.2, c=GREEN, bbox={"fc": "white", "ec": "none", "pad": 2.0})
    line(a, (121, 162), (301, 162), "#6c839e", 0.66)
    u.txt(211, 173, "Encoder (4× down)", 9.55)
    line(a, (312, 162), (420, 162), "#6c839e", 0.66)
    u.txt(366, 173, "Decoder (4× up)", 9.55)
    u.txt(465, 162, "Interval peaks (c)", 9.25, c=BLUE)
    arrow(a, (465, 168), (465, 175), BLUE, 0.82, 5.4)
    u.txt(461.5, 184, f"P  {tt[0]:.2f} s", 8.7, c=GREEN, ha="right")
    u.txt(468.5, 184, f"S  {tt[1]:.2f} s", 8.7, c=BLUE, ha="left")
    u.txt(75.5, 165, "20.48 s", 9.05, c=DARK)
    u.txt(75.5, 178, "1,024 channels", 9.05, c=DARK)


def architecture_u(u):
    u.tag(4, 10, "a")
    a = coord(u, 0, 193.68)
    tt = fields(u, (40.4, 414, 86.5, 23.5, 82.5))
    u.txt(270, 10, "PhaseNet-DAS", 11.15)
    enc = [
        (147, 46, "E1", 16, 0),
        (174, 90, "E2", 32, 1),
        (207, 90, "", 32, 1),
        (243, 125, "E3", 64, 2),
        (267.5, 153, "E4", 128, 3),
        (292, 174.5, "E5", 256, 4),
    ]
    dec = [
        (317, 153, "D4", 128, 3),
        (342, 125, "D3", 64, 2),
        (367, 90, "D2", 32, 1),
        (393, 46, "D1", 16, 0),
    ]
    nodes = enc + dec
    rects = []
    for j, (x, y, k, n, d) in enumerate(nodes):
        if j == 2:
            rects.append(four_heads(a, x, y, compact=True))
            u.txt(x, 114, "Four heads", 8.5, c=GREEN)
            continue
        r = slab(a, x, y, d, "en" if j < 6 else "de", compact=True)
        rects.append(r)
        u.txt(x, y - r[1] - 6.4, k, 9.15)
        u.txt(x, y + r[1] + 6.7, str(n), 8.6, c=DARK)
    arrow(a, (129.3, 46), (137.5, 46))
    arrow(a, (402.8, 46), (412, 46))
    for j in range(9):
        x, y, *_ = nodes[j]
        xx, yy, *_ = nodes[j + 1]
        if j == 1:
            arrow(a, (x + 10.2, y), (xx - 15.4, y), GREEN, 1, 5.65)
        elif j == 2:
            line(a, (222, 90), (229.5, 90), GREEN, 1.02)
            dots(a, 229.5, 90, c=GREEN, s=3.35)
            arrow(a, (229.5, 90), (232.9, 121.5), GREEN, 1.05, 6.2)
        elif j < 5:
            xp = x + rects[j][0] + 1.2
            xq = xx - rects[j + 1][0] - 1.25
            yp = y + rects[j][1] * 0.43
            yq = yy - rects[j + 1][1] * 0.32
            arrow(a, (xp, yp), (xq, yq), lw=0.87, size=5.7)
        else:
            xp = x + rects[j][0] + 1.25
            xq = xx - rects[j + 1][0] - 1.2
            yp = y - rects[j][1] * 0.4
            yq = yy + rects[j + 1][1] * 0.46
            arrow(a, (xp, yp), (xq, yq), lw=0.87, size=5.7)
    for j, q in [(0, 9), (2, 8), (3, 7), (4, 6)]:
        x, y, *_ = nodes[j]
        xx = nodes[q][0]
        arrow(
            a,
            (229.5 if j == 2 else x + rects[j][0] + 2.4, y),
            (xx - rects[q][0] - 2.5, y),
            GREEN if j == 2 else "#858e96",
            lw=1.06 if j == 2 else 0.89,
            size=6.2,
        )
    u.txt(270, 37.3, "Skip connections", 9.0, c=DARK)
    u.txt(196, 61, "Temporal sampling (b)", 9.4, ha="left", c=GREEN)
    line(a, (207, 67.7), (207, 72.2), GREEN, 0.75)
    u.txt(241, 82, "E2′", 9.35, c=GREEN)
    u.txt(164, 151, "Encoder", 10.05)
    u.txt(164, 164, "4× down", 9.3, c=DARK)
    u.txt(378, 151, "Decoder", 10.05)
    u.txt(378, 164, "4× up", 9.3, c=DARK)
    u.txt(458, 146, "Interval peaks (c)", 9.55, c=BLUE)
    arrow(a, (458, 152), (458, 162), BLUE, 0.92, 5.6)
    u.txt(453, 171, f"P  {tt[0]:.2f} s", 8.95, c=GREEN, ha="right")
    u.txt(462, 171, f"S  {tt[1]:.2f} s", 8.95, c=BLUE, ha="left")
    u.txt(458, 184, "Channel 3805", 8.75, c=DARK)
    u.txt(84, 153, "20.48 s", 9.1, c=DARK)
    u.txt(84, 166, "1,024 channels", 9.1, c=DARK)
    u.txt(84, 182, "KKFLS  11707188", 8.65, c=DARK)


def architecture(u):
    layout = os.environ.get("FIG2_LAYOUT", "horizontal")
    if layout == "horizontal":
        architecture_horizontal(u)
    elif layout == "unet":
        architecture_u(u)
    else:
        raise ValueError("FIG2_LAYOUT must be horizontal or unet.")


# Diagrams use page points, with the origin of each panel at top left.
INK = "#1e2428"
ICE = "#edf0fb"
PAPER = "white"


class Drawing:
    def __init__(self, u, x, y, w, h):
        self.u = u
        self.x, self.y = x, y
        self.a = u.ax(x, y, w, h)
        self.a.set(xlim=(0, w), ylim=(h, 0))
        self.a.axis("off")

    def text(self, x, y, t, sz=9.25, c=BLACK, **kw):
        return self.u.txt(self.x + x, self.y + y, t, sz, c=c, **kw)

    def path(self, *pts, c=INK, w=0.85, **kw):
        x, y = zip(*pts)
        kw.setdefault("solid_joinstyle", "miter")
        kw.setdefault("solid_capstyle", "butt")
        self.a.plot(x, y, color=c, lw=w, clip_on=False, **kw)

    def arrow(self, *pts, c=INK, w=0.90, head=5.5):
        if len(pts) > 2:
            self.path(*pts[:-1], c=c, w=w)
        arrow(self.a, pts[-2], pts[-1], c, w, head)

    def dot(self, x, y, c=INK, s=3.1, shape="o", open_=False):
        dots(self.a, x, y, c, shape, s, open_)

    def op(self, x, y, wd, h, t, sz=9.0, fc=PAPER, ec=INK, c=BLACK, lw=0.7):
        self.a.add_patch(
            Rectangle((x - wd / 2, y - h / 2), wd, h, facecolor=fc, edgecolor=ec, lw=lw, zorder=1)
        )
        if t:
            self.text(x, y, t, sz, c=c, linespacing=1.08)

    def circ(self, x, y, r, t, c=INK, fc=PAPER):
        self.a.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=c, lw=0.86))
        if t in ("+", "−"):
            f = 0.6 * r
            self.path((x - f, y), (x + f, y), c=c, w=0.95)
            if t == "+":
                self.path((x, y - f), (x, y + f), c=c, w=0.95)

    def label(self, x, y, t, sz=9, c=INK, **kw):
        self.text(x, y, t, sz, c=c, bbox={"fc": "white", "ec": "none", "pad": 1.85}, **kw)


def tracks(d, x0, x1, y, step):
    # Five fixed fibre positions. Horizontal arrows represent earlier or
    # later reads. They do not encode measured durations or weights.
    xc = (x0 + x1) / 2
    d.path((xc, y - step * 2 - 4), (xc, y + step * 2 + 4), c="#72847c", w=0.66, ls=(0, (2.3, 2.1)))
    for i, frac in enumerate([-0.54, 0.51, 0, 0.78, 0.65]):
        yy = y + (i - 2) * step
        d.path((x0, yy), (x1, yy), c="#aebeb7", w=0.60)
        if frac == 0:
            d.dot(xc, yy, BLACK, 5, "s")
        else:
            xp = xc + frac * (x1 - x0) / 2
            direction = -1 if frac < 0 else 1
            d.arrow((xc, yy), (xp - direction * 3.3, yy), c=GREEN, w=0.83, head=4.67)
            d.dot(xp, yy, GREEN, 5)


def sampling_detail(u):
    # Q, K and the learned offset bias use normalized E2. V and the
    # residual connection use E2 before normalization, as in model.py.
    y = 198
    u.tag(4, y + 12, "b")
    d = Drawing(u, 0, y, 518.4, 190)
    d.text(30, 12, "Centre-anchored temporal sampling", 10.8, ha="left")
    d.dot(299, 12, BLACK, 4.8, "s")
    d.text(307, 12, "Centre fixed at t", 9.1, ha="left")
    d.dot(393, 12, GREEN, 5)
    d.text(401, 12, "Neighbour at t + 7b", 9.1, ha="left")
    slab(d.a, 15, 88, 2, "en")
    d.text(15, 59, "E2", 9.65)
    d.arrow((26, 88), (38, 88))
    d.dot(32, 88)
    d.op(60, 88, 41, 27, "Layer\nnorm", 9.0)
    d.arrow((82, 88), (93, 88))
    d.dot(86, 88)
    d.op(120, 88, 51, 27, "3×3 conv\ntanh")
    d.arrow((147, 88), (164, 88), c=GREEN)
    d.dot(153, 88, GREEN)
    d.text(120, 67, "Bias b", 9.2, c=GREEN)
    d.arrow((86, 88), (86, 36), (301, 36), (301, 74), w=0.79)
    d.label(185, 36, "Query Q", 9.2)
    # The score branch retains b for every position, including the centre.
    d.arrow((153, 88), (153, 54), (273, 54), (273, 74), c=GREEN)
    d.label(211, 54, "Keep centre bias", 9.1, c=GREEN)
    d.text(201, 69, "Zero centre shift", 9.1, c=GREEN)
    d.op(200, 106, 68, 58, "", fc="#f8fbf9", ec="#97b3a3", lw=0.6)
    tracks(d, 170, 230, 106, 11)
    d.text(200, 149, "Linear interpolation of K and V", 8.95)
    d.arrow((86, 88), (86, 113), (164, 113), w=0.8)
    d.label(121, 113, "Key K", 8.95)
    d.arrow((32, 88), (32, 129), (164, 129), w=0.8)
    d.label(121, 129, "Value V", 8.95)
    d.arrow((236, 91), (256, 91))
    d.text(246, 82, r"$\widetilde{K}$", 9.2)
    d.op(292, 91, 68, 30, r"$Q\!\cdot\!\widetilde{K}\,/\sqrt{D}$" + "\n" + r"$+\,b+r$", 9.6)
    d.arrow((328, 91), (339, 91))
    d.op(364, 91, 45, 20, "Softmax")
    d.arrow((364, 103), (364, 116))
    d.text(374, 109, "a", 9.65, fontstyle="italic")
    d.arrow((236, 127), (327, 127))
    d.label(269, 127, r"$\widetilde{V}$", 9.45)
    d.op(364, 127, 69, 17, "Weighted sum", 8.6)
    d.arrow((400, 127), (408, 127))
    d.circ(415, 127, 5.6, "−")
    # At the centre the timing mask sets the offset to zero. The sampled
    # centre value is therefore exactly the unshifted V at the query time.
    d.dot(303, 127)
    d.arrow((303, 127), (303, 151), (415, 151), (415, 135), w=0.78)
    d.label(357, 151, "Centre V", 8.95)
    d.arrow((423, 127), (438, 127))
    d.text(432, 117, "Δv", 9.4, c=GREEN)
    d.text(475, 57, "Other heads", 9.2)
    for k in range(3):
        x = 475 + (k - 1) * 22.5
        d.a.add_patch(Rectangle((x - 9.0, 70), 18, 25, fc="#e1f3e9", ec=GREEN, lw=0.7))
        d.text(x, 82.5, "Δv", 9.2, c=GREEN)
        d.arrow((x, 97), (x, 116.5), c=GREEN, w=0.79)
    d.op(475, 127, 70, 17, "Concatenate", 8.85, PAPER, INK)
    d.arrow((475, 137), (475, 143))
    d.op(475, 153, 70, 17, "1×1 projection", 8.55, PAPER, INK)
    d.arrow((475, 162.5), (475, 172), c=GREEN)
    d.text(491, 168, "× γ", 9.2, GREEN)
    d.dot(32, 129)
    d.arrow((32, 129), (32, 179), (467, 179), w=0.79)
    d.label(238, 179, "Residual connection from E2", 9.1)
    d.circ(475, 179, 5.8, "+", GREEN)
    d.arrow((483, 179), (494, 179), c=GREEN)
    d.text(506, 179, "E2′", 9.8, GREEN)


def interval_detail(u):
    # Blue bars are active runs. Brackets indicate groups of active indices
    # without filling a probability gap. B is higher than A in both cases.
    y = 398
    u.tag(4, y + 12, "c")
    d = Drawing(u, 0, y, 518.4, 126.88)
    d.text(30, 12, "Interval peak selection", 10.8, ha="left")
    d.path((290, 12), (307, 12), w=6.3, c=BLUE)
    d.dot(298.5, 12, "white", 3.35)
    d.text(313, 12, "Active run", 9.1, ha="left")
    d.path((380, 9), (380, 15), (397, 15), (397, 9), c=BLUE, w=0.85)
    d.text(403, 12, "Picking interval", 9.1, ha="left")
    d.text(33, 68, "Phase\nprobability", 9.1, linespacing=1.12)
    d.text(33, 88, "p(t)", 10, BLUE)
    d.arrow((62, 76), (75, 76))
    d.op(105, 76, 56, 33, "Threshold\np > τ", 9, ICE, BLUE)
    d.arrow((135, 76), (143, 76))
    d.op(182, 76, 74, 33, "Count inactive\nsamples g", 9)
    d.path((221, 76), (230, 76))
    d.dot(230, 76)
    d.text(354, 31, "p(B) > p(A)", 9.15, c=DARK)
    d.text(463, 31, "Maximum per interval", 9.05, c=DARK)
    for j, (row, rule, lab, txt) in enumerate(
        [(56, "g ≤ G", "Merge runs", "Pick B"), (106, "g > G", "Keep separate", "Pick A and B")]
    ):
        d.arrow((230, 76), (230, row), (300, row))
        d.label(264, row, rule, 9.15, c=BLUE)
        d.text(267, row - 13, lab, 8.75)
        xc = 354
        gap = [5.2, 19][j]
        w = 29
        for a, b, t in [(xc - gap - w, xc - gap, "A"), (xc + gap, xc + gap + w, "B")]:
            d.path((a, row), (b, row), c=BLUE, w=6.2)
            d.dot((a + b) / 2, row, "white", 3.55)
            d.text((a + b) / 2, row - 11, t, 8.85)
        spans = (
            [(xc - w - gap, xc + w + gap)]
            if j == 0
            else [(xc - w - gap, xc - gap), (xc + gap, xc + gap + w)]
        )
        for a, b in spans:
            d.path((a, row + 7), (a, row + 12), (b, row + 12), (b, row + 7), c=BLUE, w=0.85)
        d.arrow((408, row), (432, row))
        d.text(469, row, txt, 9.1, BLUE)


def fig2():
    u = Figure(2)
    architecture(u)
    sampling_detail(u)
    interval_detail(u)
    u.save()
