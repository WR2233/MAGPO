"""Sable の簡略アーキテクチャ図(エンコーダ・デコーダ、critic/actor、入出力)。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

G, B, R, O = "#7cb86f", "#4f86b8", "#c96a6a", "#d2742c"
fig, ax = plt.subplots(figsize=(9, 7.4)); ax.set_xlim(0, 18); ax.set_ylim(0, 14.4); ax.axis("off")

def box(x, y, w, h, t, fc, tc="white", fs=12):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.3", fc=fc, ec="k", lw=1.3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", color=tc, fontsize=fs)

def arr(x0, y0, x1, y1, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.6, color="k", ls=ls, shrinkA=0, shrinkB=0))

# left column
box(0.5, 0.3, 6.5, 1.6, "Observations\n$o^1_t, \\ldots, o^N_t$", G, "k")
box(0.5, 3.6, 6.5, 2.0, "Encoder", B, fs=14)
box(0.5, 7.2, 6.5, 1.6, "$\\hat o^1_t, \\ldots, \\hat o^N_t$", G, "k", fs=20)
box(0.5, 10.0, 6.5, 1.3, "MLP", O)
box(0.5, 12.3, 6.5, 1.8, "Values\n$v(\\hat o^1_t), \\ldots, v(\\hat o^N_t)$", R)
arr(3.75, 1.9, 3.75, 3.6); arr(3.75, 5.6, 3.75, 7.2); arr(3.75, 8.8, 3.75, 10.0); arr(3.75, 11.3, 3.75, 12.3)
# right column
box(11.0, 0.3, 6.0, 1.6, "Previous action\n$a^{m-1}_t$", G, "k")
box(11.0, 3.6, 6.0, 2.0, "Decoder", B, fs=14)
box(11.0, 12.3, 6.0, 1.8, "Action  $a^m_t$", R)
box(12.0, 8.0, 4.0, 1.3, "MLP", O)
arr(14.0, 1.9, 14.0, 3.6); arr(14.0, 5.6, 14.0, 8.0); arr(14.0, 9.3, 14.0, 12.3)
# \hat o -> decoder (second branch)
ax.plot([7.0, 9.0, 9.0], [8.0, 8.0, 4.6], "k", lw=1.6); arr(9.0, 4.6, 11.0, 4.6)
ax.text(9.15, 4.95, "$\\hat o^m_t$", fontsize=15, ha="left", va="bottom")
# action feedback
ax.plot([17.0, 17.7, 17.7], [13.2, 13.2, 1.1], "k--", lw=1.6); arr(17.7, 1.1, 17.0, 1.1, "--")
plt.savefig("figures/07_architecture/150_sable_architecture_simple.png", dpi=170, bbox_inches="tight")
