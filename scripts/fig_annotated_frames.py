"""JOE Fig. 2: annotated full frames covering all ten debris classes (replaces the crop grid).

Picks frames from different reconstructed scenes (not the scenes shown in the scene-
reconstruction figure) whose annotated boxes together cover the ten debris classes (greedy set cover,
fewest frames first, then most classes per frame), and draws each fan image with its annotated boxes and
class labels in two rows of three slots, the sixth holding the class key. Wall boxes are drawn thin and grey
without a label. 600 dpi at the printed width.

  cd ~/Projects/sonar_edge && uv run --with matplotlib python scripts/fig_annotated_frames.py
  -> paper/figures/annotated_frames.png (paper/ is a separate private repo; skipped if absent)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from sonar_edge.data import class_names, load_frames

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures" / "annotated_frames.png"
DPI, TEXTWIDTH = 600, 6.5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "pdf.fonttype": 42})
# Okabe-Ito plus two extra tones: distinguishable for common colour-vision deficiencies.
PALETTE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#FFFFFF", "#9AE65C", "#FF6F91"]
SCENE_FIG_FRAMES = (18, 187, 151, 124)   # frames of the scene-reconstruction figure


def pick(frames, debris):
    """Greedy set cover over frames of distinct scenes: each step takes the frame adding the most uncovered
    debris classes (ties: fewest boxes, then lowest index) until all ten classes are covered."""
    group = json.loads((ROOT / "splits" / "scene_folds_v1.json").read_text())["group"]
    used = {group[str(i)] for i in SCENE_FIG_FRAMES}
    chosen, covered = [], set()
    while covered != debris:
        cand = [f for f in frames if group[str(f.index)] not in used]
        f = min(cand, key=lambda f: (-len(({b.cls for b in f.boxes} & debris) - covered), len(f.boxes), f.index))
        gain = ({b.cls for b in f.boxes} & debris) - covered
        if not gain:
            raise SystemExit("no cover found")
        chosen.append(f)
        covered |= gain
        used.add(group[str(f.index)])
    return sorted(chosen, key=lambda f: f.index)


def main():
    frames = load_frames()
    classes = [c for c in class_names(frames) if c != "Wall"]
    colour = dict(zip(classes, PALETTE))
    chosen = pick(frames, set(classes))
    # Two rows of three portrait frames (480 x 320 px); the sixth slot holds the class key.
    fig, grid = plt.subplots(2, 3, figsize=(TEXTWIDTH, 6.55))
    axes = grid.ravel()
    for ax, (letter, f) in zip(axes, zip("abcde", chosen)):
        img = f.load()
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for b in f.boxes:
            if b.cls == "Wall":
                ax.add_patch(Rectangle((b.x, b.y), b.w, b.h, fill=False, ec="#9a9a9a", lw=0.7, ls=(0, (2.5, 2))))
                continue
            col = colour[b.cls]
            ax.add_patch(Rectangle((b.x, b.y), b.w, b.h, fill=False, ec=col, lw=1.4))
            right = b.x + b.w / 2 > img.shape[1] / 2   # labels of right-hand boxes end at the box's right edge
            ax.text(b.x + b.w if right else b.x, b.y - 3, b.cls.replace("-", " "), color=col, fontsize=8.5,
                    fontweight="bold", va="bottom", ha="right" if right else "left",
                    bbox=dict(boxstyle="square,pad=0.12", fc="black", ec="none", alpha=0.7))
        ax.set_title(f"({letter}) Frame {f.index}", fontsize=9, loc="left", pad=3)
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    key = axes[5]
    key.axis("off")
    handles = [Rectangle((0, 0), 1, 1, fill=False, ec=colour[c], lw=2.2) for c in classes]
    handles.append(Rectangle((0, 0), 1, 1, fill=False, ec="#9a9a9a", lw=1.0, ls=(0, (2.5, 2))))
    # Dark key, as the boxes appear on the sonar image (the white Standing bottle swatch needs it).
    leg = key.legend(handles, [c.replace("-", " ") for c in classes] + ["Tank wall"], loc="center", frameon=True,
                     facecolor="black", edgecolor="black", framealpha=1, labelcolor="white", fontsize=9,
                     handlelength=1.6, labelspacing=0.7, borderpad=0.9, title="Classes", title_fontsize=9.5)
    leg.get_title().set_color("white")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.965, bottom=0.005, wspace=0.04, hspace=0.07)
    if OUT.parent.exists():
        fig.savefig(OUT, dpi=DPI)
    print("frames", [f.index for f in chosen], "classes",
          sorted(set().union(*({b.cls for b in f.boxes} for f in chosen)) - {"Wall"}))


if __name__ == "__main__":
    main()
