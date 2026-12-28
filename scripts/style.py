"""Figure sizes in points. Each panel is positioned from the upper left."""

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Text

R = Path(__file__).resolve().parents[1]
D = R / "evaluation" / "data"
CHINESE = os.getenv("FIG_LANG", "en").lower() == "zh"
O = Path(os.getenv("PLOT_OUTPUT", str(R / ("figures_zh" if CHINESE else "figures"))))
sys.path.insert(0, str(R))
O.mkdir(exist_ok=True, parents=True)
W = 518.4
HEIGHT = {
    "1": 358.56,
    "2": 524.88,
    "2a": 193.68,
    "3": 339.84,
    "4": 216.00,
    "5": 331.2,
    "S1": 217.44,
    "S2": 213.84,
}


BLACK = "#111111"
DARK = "#444444"
GRAY = "#878787"
LIGHT = "#d6d6d6"
GREEN = "#00824b"
BLUE = "#314dba"
RED = "#ab3626"
FIELD = LinearSegmentedColormap.from_list(
    "strain", ["#2a0d65", "#7872c1", "#cac8e4", "#ffffff", "#efd4d9", "#b84c61", "#620027"], N=513
)
DASH = (0, (4.0, 2.7))
DOT = (0, (1.6, 2.25))
BASE = {
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 9.7,
    "text.color": BLACK,
    "axes.labelcolor": BLACK,
    "axes.edgecolor": "#1b1b1b",
    "axes.linewidth": 0.64,
    "axes.labelsize": 9.85,
    "axes.labelpad": 3.4,
    "axes.titlesize": 10.75,
    "axes.titlepad": 4.25,
    "axes.titleweight": "normal",
    "axes.unicode_minus": True,
    "axes.grid": False,
    "axes.axisbelow": True,
    "xtick.labelsize": 9.15,
    "ytick.labelsize": 9.15,
    "xtick.major.size": 3.25,
    "ytick.major.size": 3.25,
    "xtick.major.pad": 2.75,
    "ytick.major.pad": 2.75,
    "xtick.major.width": 0.61,
    "ytick.major.width": 0.61,
    "xtick.color": BLACK,
    "ytick.color": BLACK,
    "xtick.top": False,
    "ytick.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "lines.linewidth": 1.13,
    "lines.markersize": 4.5,
    "lines.solid_capstyle": "round",
    "legend.frameon": False,
    "legend.fontsize": 9.05,
    "legend.labelspacing": 0.35,
    "legend.handletextpad": 0.53,
    "legend.handlelength": 1.6,
    "legend.borderpad": 0.26,
    "legend.borderaxespad": 0.35,
    "legend.columnspacing": 1.3,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "pdf.compression": 7,
    "svg.fonttype": "none",
    "svg.hashsalt": "MLSubDAS-CookInlet-2026",
    "svg.image_inline": True,
    "path.simplify": False,
    "image.composite_image": False,
}


def read(file):
    return json.loads((D / file).read_text(encoding="utf-8"))


def records(file):
    with (D / file).open(encoding="utf8", newline="") as x:
        return list(csv.DictReader(x))


def load(key):
    return np.load(D / (key + ".npz"), allow_pickle=False)


def num(v, d=3, plus=False):
    txt = f"{v:+.{d}f}" if plus else f"{v:.{d}f}"
    return txt.replace("-", "−")


def marker(key, label, c=BLACK, open_=False, size=5.5):
    return Line2D(
        [],
        [],
        ls="none",
        marker=key,
        ms=size,
        mec=c,
        mfc="white" if open_ else c,
        color=c,
        mew=0.92 if open_ else 0.5,
        label=label,
    )


def dots(ax, x, y, c=BLACK, key="o", s=5.0, hollow=False, **kw):
    kw.setdefault("zorder", 5)
    return ax.plot(
        x,
        y,
        ls="none",
        marker=key,
        ms=s,
        mfc="white" if hollow else c,
        mec=c,
        mew=0.92 if hollow else 0.4,
        color=c,
        **kw,
    )[0]


class Figure:
    def __init__(self, no, area=None):
        self.no = str(no)
        # Area, if supplied, gives left, top, width and height in points.
        self.x0, self.y0, self.W, self.H = area if area is not None else (0, 0, W, HEIGHT[self.no])
        self.f = plt.figure(figsize=(self.W / 72, self.H / 72), dpi=144)

    def ax(self, x, y, w, h, **opts):
        return self.f.add_axes(
            [(x - self.x0) / self.W, 1 - (y - self.y0 + h) / self.H, w / self.W, h / self.H], **opts
        )

    def txt(self, x, y, t, sz=9.7, ha="center", c=BLACK, **kw):
        kw.setdefault("va", "center")
        return self.f.text(
            (x - self.x0) / self.W, 1 - (y - self.y0) / self.H, t, fontsize=sz, ha=ha, color=c, **kw
        )

    def tag(self, x, y, k):
        return self.txt(x, y, "(" + k + ")", 12.4, ha="left")

    def leg(self, handles, x, y, **kw):
        kw.setdefault("ncol", len(handles))
        return self.f.legend(
            handles=handles,
            loc="center",
            bbox_to_anchor=((x - self.x0) / self.W, 1 - (y - self.y0) / self.H),
            **kw,
        )

    def save(self):
        if CHINESE:
            from zh_labels import translate

            translate(self.f)
        if os.getenv("QA"):
            self.f.canvas.draw()
            rr = self.f.canvas.get_renderer()
            ratio = self.f.dpi / 72
            tmp = []
            for el in self.f.findobj(Text):
                if not el.get_visible() or not el.get_text().strip():
                    continue
                bbox = el.get_window_extent(rr)
                if bbox.width < 0.5:
                    continue
                tmp.append(
                    [
                        el.get_text(),
                        round(el.get_fontsize(), 2),
                        [
                            round(v, 2)
                            for v in [
                                bbox.x0 / ratio,
                                self.H - bbox.y1 / ratio,
                                bbox.x1 / ratio,
                                self.H - bbox.y0 / ratio,
                            ]
                        ],
                    ]
                )
            (Path(os.environ["QA"]) / ("boxes" + self.no + ".json")).write_text(
                json.dumps(tmp, ensure_ascii=False)
            )
        for suffix in os.getenv("FIG_FORMATS", "pdf,svg,png").split(","):
            md = {
                "pdf": {
                    "CreationDate": None,
                    "ModDate": None,
                    "Title": "MLSubDAS | Figure " + self.no,
                    "Creator": "Matplotlib",
                },
                "svg": {"Date": None, "Title": "MLSubDAS | Figure " + self.no},
                "png": {},
            }[suffix]
            # Outline only the three math labels in SVG. Browser font substitution
            # can otherwise detach STIX accents and the radical from their letters.
            math_labels = []
            if suffix == "svg" and self.no in {"2", "2b", "2bc"}:
                from matplotlib.patheffects import Normal

                math_labels = [t for t in self.f.texts if t.get_text().startswith("$")]
                for label in math_labels:
                    label.set_path_effects([Normal()])
            try:
                self.f.savefig(
                    O / f"Fig{self.no}.{suffix}",
                    dpi=600,
                    metadata=md,
                    facecolor="white",
                )
            finally:
                for label in math_labels:
                    label.set_path_effects([])
        plt.close(self.f)
        print("Fig" + self.no, flush=True)
