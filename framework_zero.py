"""CVPR-style figure for the zero mode (test-stream reference) of VisualAD-DINOv3.

Same visual language as framework.py, but the inference pipeline is drawn for
``test.py --dual_branch --dual_branch_mode zero``:

  A  per-image forward   : frozen CLIP branch + frozen DINOv3 patch buffer
  B  per-class bank      : leave-one-image-out test-stream kNN bank -> pixel map
  C  image-level scoring : CLIP-selected patches -> DINO rarity -> RsCIN

Writes framework_zero.pdf / .svg / .png beside this script.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from framework import CANVAS, COLORS, FONTS, STYLE, add_text, arrow, draw_heatmap


DATA_FILL = "#eaf7ee"
DATA_EDGE = "#2f855a"

# (x, y, w, h) in normalized figure coordinates
BOX = {
    "input": (0.020, 0.700, 0.070, 0.115),
    "clip": (0.120, 0.735, 0.300, 0.120),
    "dino": (0.120, 0.610, 0.300, 0.100),
    "consistency": (0.520, 0.755, 0.140, 0.100),
    "clip_fused": (0.690, 0.760, 0.130, 0.090),
    "buffer": (0.462, 0.600, 0.293, 0.095),
    "bank": (0.170, 0.395, 0.255, 0.150),
    "fusion": (0.490, 0.410, 0.165, 0.120),
    "pixel_out": (0.720, 0.395, 0.150, 0.140),
    "query": (0.135, 0.170, 0.180, 0.110),
    "rarity": (0.345, 0.170, 0.195, 0.110),
    "fuse_rscin": (0.570, 0.170, 0.165, 0.110),
    "image_out": (0.765, 0.162, 0.175, 0.128),
    # header legend swatches
    "lg_frozen": (0.570, 0.948, 0.013, 0.019),
    "lg_learn": (0.650, 0.948, 0.013, 0.019),
    "lg_test": (0.730, 0.948, 0.013, 0.019),
    "lg_buffer": (0.828, 0.948, 0.013, 0.019),
    "lg_output": (0.912, 0.948, 0.013, 0.019),
}


def rbox(ax, key, fill, edge, dashed=False, lw=None, z=3):
    x, y, w, h = BOX[key]
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={STYLE['padding']},rounding_size={STYLE['rounding']}",
        facecolor=fill, edgecolor=edge,
        linewidth=lw or STYLE["box_lw"],
        linestyle=(0, STYLE["dash"]) if dashed else "solid",
        zorder=z,
    )
    ax.add_patch(patch)


def btext(ax, key, title, details, title_size="module", detail_size="micro",
          title_color="ink", detail_color="muted"):
    x, y, w, h = BOX[key]
    cx, cy = x + w / 2.0, y + h / 2.0
    n = len(details)
    top = cy + n * STYLE["line_step"] / 2.0
    add_text(ax, cx, top, title, size=title_size, weight="bold", color=title_color)
    for i, line in enumerate(details, start=1):
        add_text(ax, cx, top - i * STYLE["line_step"], line,
                 size=detail_size, color=detail_color)


def path(ax, points, aux=False):
    arrow(ax, points, auxiliary=aux)


def draw_input(ax):
    rbox(ax, "input", COLORS["loss_fill"], COLORS["line"])
    x, y, w, h = BOX["input"]
    ax.add_patch(Rectangle((x + 0.14*w, y + 0.14*h), 0.72*w, 0.72*h,
                           facecolor="#cbd4da", edgecolor="none", zorder=4))
    ax.add_patch(Rectangle((x + 0.35*w, y + 0.20*h), 0.30*w, 0.58*h,
                           facecolor="#8198a5", edgecolor=COLORS["line"],
                           linewidth=STYLE["inner_lw"], zorder=5))
    ax.add_patch(Circle((x + 0.58*w, y + 0.46*h), 0.09*w,
                        facecolor=COLORS["token_a"], edgecolor=COLORS["paper"],
                        linewidth=STYLE["inner_lw"], zorder=6))
    for frac in (0.33, 0.66):
        ax.plot([x + frac*w, x + frac*w], [y + 0.14*h, y + 0.86*h],
                color=COLORS["paper"], linewidth=0.35, zorder=7)
        ax.plot([x + 0.14*w, x + 0.86*w], [y + frac*h, y + frac*h],
                color=COLORS["paper"], linewidth=0.35, zorder=7)


def draw_map_stack(ax, x, y, w, h, count=4, dx=0.005, dy=0.005):
    for i in range(count):
        draw_heatmap(ax, x + i*dx, y + i*dy, w, h, phase=(i - 1.5) * 0.02, z=6 + i)


def draw_header(ax):
    add_text(ax, 0.020, 0.960, "VisualAD-DINOv3 · Zero Mode",
             size="panel", weight="bold", ha="left")
    add_text(ax, 0.020, 0.930,
             "no target-domain normals · no labels · no training — reference = the unlabeled test stream itself",
             size="micro", color="muted", ha="left")

    add_text(ax, 0.560, 0.958, "Legend", size="micro", weight="bold", ha="right")
    items = [
        ("lg_frozen", "frozen", COLORS["frozen_fill"], COLORS["frozen_edge"], True),
        ("lg_learn", "trained", COLORS["learn_fill"], COLORS["learn_edge"], False),
        ("lg_test", "test-time", COLORS["post_fill"], COLORS["post_edge"], False),
        ("lg_buffer", "buffer", DATA_FILL, DATA_EDGE, False),
        ("lg_output", "output", COLORS["output_fill"], COLORS["output_fill"], False),
    ]
    for key, text, fill, edge, dashed in items:
        rbox(ax, key, fill, edge, dashed=dashed, lw=STYLE["inner_lw"])
        x, y, w, h = BOX[key]
        add_text(ax, x + w + 0.007, y + h/2.0, text, size="micro", ha="left")


def draw_band_a(ax):
    add_text(ax, 0.020, 0.876, "A · Per-image forward (batch = 1)",
             size="module", weight="bold", ha="left")

    draw_input(ax)

    rbox(ax, "clip", COLORS["frozen_fill"], COLORS["frozen_edge"], dashed=True)
    btext(ax, "clip", "CLIP ViT-L/14@336px · frozen",
          ["A/N tokens · ln_post · SAF ×4", "SCA lr=0 (untrained) · refiner"])

    rbox(ax, "dino", COLORS["frozen_fill"], COLORS["frozen_edge"], dashed=True)
    btext(ax, "dino", "DINOv3 ViT-L/16 · frozen",
          ["taps {6,12,18,24}", "patch feat [1024,32,32]"])

    draw_map_stack(ax, 0.455, 0.790, 0.028, 0.048, count=4)
    add_text(ax, 0.470, 0.768, "4 maps", size="micro", color="muted")

    rbox(ax, "consistency", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "consistency", "Consistency",
          ["5×5 local variance", "softmax layer w."])

    rbox(ax, "clip_fused", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "clip_fused", "clip_fused", ["[518, 518]"])

    rbox(ax, "buffer", DATA_FILL, DATA_EDGE)
    btext(ax, "buffer", "Per-class DINO patch buffer",
          ["L2-norm patches · fp16", "all test images of the class"])

    path(ax, [(0.092, 0.780), (0.118, 0.800)])
    path(ax, [(0.092, 0.735), (0.118, 0.665)])
    path(ax, [(0.422, 0.795), (0.453, 0.808)])
    path(ax, [(0.491, 0.812), (0.518, 0.805)])
    path(ax, [(0.662, 0.805), (0.688, 0.805)])
    path(ax, [(0.422, 0.660), (0.460, 0.650)])


def draw_band_b(ax):
    add_text(ax, 0.020, 0.556, "B · Test-stream bank (pixel level)",
             size="module", weight="bold", ha="left")

    rbox(ax, "bank", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "bank", "Leave-one-image-out bank",
          ["class test stream · ≤600k patches",
           "kNN k=3: 1 − mean top-3 cosine",
           "per-layer robust-z → layer mean",
           "LNAMD degrees {1,3,5} → 518²"])

    rbox(ax, "fusion", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "fusion", "z-fusion",
          ["(1−w)z_bank + w·z_clip", "w = 0 → bank only"])

    rbox(ax, "pixel_out", COLORS["output_fill"], COLORS["output_fill"])
    x, y, w, h = BOX["pixel_out"]
    add_text(ax, x + 0.5*w, y + 0.84*h, "Pixel-level Map",
             size="output", weight="bold", color="output_text")
    draw_heatmap(ax, x + 0.38*w, y + 0.36*h, 0.24*w, 0.32*h, phase=0.0, z=7)
    add_text(ax, x + 0.5*w, y + 0.12*h, "Pixel-AUROC", size="micro", color="output_text")

    # buffer -> bank
    path(ax, [(0.500, 0.598), (0.500, 0.570), (0.400, 0.570), (0.400, 0.547)])
    # bank -> fusion -> pixel output
    path(ax, [(0.427, 0.470), (0.488, 0.470)])
    path(ax, [(0.657, 0.470), (0.718, 0.470)])
    # clip_fused -> fusion (aux, right-hand channel above the pixel output)
    path(ax, [(0.820, 0.780), (0.845, 0.780), (0.845, 0.560),
              (0.640, 0.560), (0.640, 0.532)], aux=True)


def draw_band_c(ax):
    add_text(ax, 0.020, 0.338, "C · Image-level score (still no labels)",
             size="module", weight="bold", ha="left")

    rbox(ax, "query", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "query", "Query selection",
          ["top-1% of clip_fused", "patch idx @ 32×32"])

    rbox(ax, "rarity", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "rarity", "DINO patch rarity",
          ["5-NN in other images", "r = 1 − mean cosine"])

    rbox(ax, "fuse_rscin", COLORS["post_fill"], COLORS["post_edge"])
    btext(ax, "fuse_rscin", "w=0 fusion + RsCIN",
          ["0·z(topk) + 1·z(rarity)", "CLS graph k={5,10,20}"])

    rbox(ax, "image_out", COLORS["output_fill"], COLORS["output_fill"])
    x, y, w, h = BOX["image_out"]
    add_text(ax, x + 0.5*w, y + 0.83*h, "Image-level Score",
             size="output", weight="bold", color="output_text")
    ax.add_patch(Rectangle((x + 0.16*w, y + 0.34*h), 0.68*w, 0.10*h,
                           facecolor="#596579", edgecolor="none", zorder=7))
    ax.add_patch(Rectangle((x + 0.16*w, y + 0.34*h), 0.47*w, 0.10*h,
                           facecolor=COLORS["token_a"], edgecolor="none", zorder=8))
    add_text(ax, x + 0.5*w, y + 0.14*h, "Sample-AUROC", size="micro", color="output_text")

    path(ax, [(0.317, 0.225), (0.343, 0.225)])
    path(ax, [(0.542, 0.225), (0.568, 0.225)])
    path(ax, [(0.737, 0.225), (0.763, 0.225)])

    # clip_fused -> query (aux, down the corridor left of the buffer/bank)
    path(ax, [(0.740, 0.758), (0.740, 0.724), (0.444, 0.724),
              (0.444, 0.312), (0.225, 0.312), (0.225, 0.282)], aux=True)
    # CLIP CLS token -> RsCIN (aux, right-hand channel)
    path(ax, [(0.820, 0.800), (0.900, 0.800), (0.900, 0.310),
              (0.720, 0.310), (0.720, 0.282)], aux=True)
    add_text(ax, 0.805, 0.322, "CLS [1024]", size="micro", color="post_edge")

    # buffered DINO patches -> rarity (aux)
    path(ax, [(0.740, 0.596), (0.690, 0.596), (0.690, 0.300),
              (0.500, 0.300), (0.500, 0.282)], aux=True)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"],
        "font.size": FONTS["detail"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "figure.facecolor": COLORS["paper"],
        "savefig.facecolor": COLORS["paper"],
    })

    fig = plt.figure(figsize=CANVAS["size_in"], facecolor=COLORS["paper"])
    ax = fig.add_axes(CANVAS["axes"])
    ax.set_xlim(*CANVAS["xlim"])
    ax.set_ylim(*CANVAS["ylim"])
    ax.axis("off")

    for y in (0.588, 0.372, 0.096):
        ax.plot([0.015, 0.985], [y, y], color=COLORS["divider"],
                linewidth=STYLE["inner_lw"], zorder=1)

    draw_header(ax)
    draw_band_a(ax)
    draw_band_b(ax)
    draw_band_c(ax)

    add_text(ax, 0.020, 0.070,
             "Transductive — needs the whole unlabeled test stream of a class (≥4 images); "
             "scores depend on test-set composition, not single-image online inference.",
             size="micro", color="muted", ha="left")
    add_text(ax, 0.020, 0.047,
             "Pixel map ← DINO test-stream bank (CLIP only if w>0) · "
             "Image score ← CLIP-selected patches measured by DINO rarity + CLS graph.",
             size="micro", color="muted", ha="left")

    out = Path(__file__).resolve().parent
    metadata = {"Title": "VisualAD-DINOv3 Zero-Mode Framework", "Creator": "Python + Matplotlib"}
    fig.savefig(out / "framework_zero.pdf", format="pdf", metadata=metadata)
    fig.savefig(out / "framework_zero.svg", format="svg", metadata=metadata)
    fig.savefig(out / "framework_zero.png", format="png", dpi=CANVAS["dpi"], metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
