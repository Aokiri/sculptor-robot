"""Side view of the chisel near its target, with every symbol of the resolved-rate controller.

Draws docs/media/chisel_axis.png:  python docs/figures/chisel_axis.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Polygon, Rectangle

OUT = Path(__file__).resolve().parents[1] / "media" / "chisel_axis.png"
SIZE = 3.0                      # cube side [cm]
MARBLE, STATUE, STEEL = "#ebebe0", "#a0522d", "#7a7a7a"
CURRENT, TARGET = "#e07b1a", "#2f6db3"


def chisel(ax, point, angle_down, **style):
    """Body and cone of the chisel, with its point at `point`, pointing down by angle_down degrees."""
    a = np.array([np.cos(np.radians(angle_down)), -np.sin(np.radians(angle_down))])
    n = np.array([-a[1], a[0]])
    tip_len, tip_half, body_half, body_len = 3.0, 0.75, 0.6, 7.0
    base = point - tip_len * a
    ax.add_patch(Polygon([point, base + tip_half * n, base - tip_half * n], closed=True, **style))
    back = base - body_len * a
    ax.add_patch(Polygon([base + body_half * n, back + body_half * n, back - body_half * n, base - body_half * n],
                         closed=True, **style))
    return a


fig, ax = plt.subplots(figsize=(9, 9))
# A corner of the block around the target cube: the cubes up and toward the robot are gone already
for i in range(-3, 5):
    for k in range(-4, 3):
        x, z = i * SIZE - SIZE / 2, k * SIZE - SIZE / 2
        if i >= 0 and k <= 0:
            statue = i >= 3 and k <= -1
            ax.add_patch(Rectangle((x, z), SIZE, SIZE, facecolor=STATUE if statue else MARBLE,
                                   edgecolor="#9a9a90", lw=0.8, zorder=1))
        else:
            ax.add_patch(Rectangle((x, z), SIZE, SIZE, fill=False, edgecolor="#d8d8d2", lw=0.6, ls=":", zorder=0))
ax.add_patch(Rectangle((-SIZE / 2, -SIZE / 2), SIZE, SIZE, fill=False, edgecolor=TARGET, lw=2.2, zorder=3))

x_target = np.array([0.0, 0.0])
k_q = np.array([-7.0, 6.0])
a_star = chisel(ax, x_target, 30, fill=False, edgecolor=TARGET, ls="--", lw=1.5, zorder=4)
a = chisel(ax, k_q, 52, facecolor=STEEL, edgecolor="#4a4a4a", lw=1.0, zorder=5)

# The two errors, drawn from the current point of the tip
L = 6.0
ax.annotate("", k_q + L * a, k_q, arrowprops=dict(arrowstyle="-|>", color=CURRENT, lw=3.2, mutation_scale=18), zorder=7)
ax.annotate("", k_q + L * a_star, k_q, arrowprops=dict(arrowstyle="-|>", color=TARGET, lw=2.6, mutation_scale=18), zorder=7)
ax.add_patch(Arc(k_q, 7.0, 7.0, theta1=-52, theta2=-30, color="#333333", lw=1.3, zorder=6))
ax.annotate("", x_target, k_q, arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4, ls=(0, (4, 2))), zorder=6)

ax.text(*(k_q + L * a + np.array([-6.6, -1.0])), r"$\mathbf{a}$, current axis", color=CURRENT, fontsize=12,
        fontweight="bold")
ax.text(*(k_q + L * a_star + np.array([0.4, 0.0])), r"$\mathbf{a}^\ast$, target axis" "\n" "(30° down)",
        color=TARGET, fontsize=12, va="center")
ax.text(*(k_q + np.array([0.9, 1.0])),r"$\mathbf{k}(\mathbf{q})$, point of the tip now", fontsize=11)
ax.text(0.6, -2.6, r"$\mathbf{x}^\ast$, target", fontsize=12, color=TARGET)
ax.annotate(r"$\mathbf{x}^\ast - \mathbf{k}(\mathbf{q})$", (-2.6, 2.2), xytext=(-10.5, -1.5), fontsize=12,
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))
dot = k_q + np.array([3.9, -2.3])
ax.plot(*dot, marker="o", ms=10, mfc="white", mec="#333333", zorder=8)
ax.plot(*dot, marker=".", ms=6, color="#333333", zorder=9)
ax.annotate(r"$\mathbf{a} \times \mathbf{a}^\ast$ points out of the page:" "\n"
            r"turning about it brings $\mathbf{a}$ onto $\mathbf{a}^\ast$",
            dot, xytext=(2.5, 8.5), fontsize=10.5, color="#333333",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.8))

ax.text(-12.5, -15.4,
        r"task error  $\mathbf{e} = (\,\mathbf{x}^\ast - \mathbf{k}(\mathbf{q}),\ \mathbf{a} \times \mathbf{a}^\ast\,)$,"
        "  3 values for the position and 3 for the direction", fontsize=12)
ax.text(-12.5, -17.8, r"$\dot{\mathbf{q}} \;=\; \lambda \mathbf{J}^+ \mathbf{e} \;+\; (\mathbf{I} - \mathbf{J}^+\mathbf{J})\, k_0 (\mathbf{q}_{IK} - \mathbf{q})$",
        fontsize=14)
ax.text(-9.6, -19.0, "primary task\ntip and chisel axis", fontsize=10, color=TARGET, ha="center", va="top")
ax.text(-0.4, -19.0, "secondary task: the posture, on the null space\n(it moves the joints, never the tip)", fontsize=10,
        color="#6a3d9a", ha="center", va="top")

glossary = "\n".join([
    r"$\mathbf{q}$   (7) joints of the arm now [rad]",
    r"$\dot{\mathbf{q}}$   (7) joint velocities sent to the arm [rad/s]",
    r"$\mathbf{k}(\mathbf{q})$   (3) forward kinematics: the tip now [m]",
    r"$\mathbf{x}^\ast$   (3) target of the tip, cube center [m]",
    r"$\mathbf{a},\ \mathbf{a}^\ast$   (3) chisel axis now and target [unit]",
    r"$\mathbf{J}$   (6 x 7) Jacobian of the tip",
    r"$\mathbf{J}^+$   (7 x 6) pseudo-inverse of $\mathbf{J}$",
    r"$\mathbf{I} - \mathbf{J}^+\mathbf{J}$   (7 x 7) projector on the null space",
    r"$\mathbf{q}_{IK}$   (7) IK pose at the target cube [rad]",
    r"$\lambda = 3,\ k_0 = 2$   gains of the two tasks [1/s]",
])
ax.text(-12.7, -2.0, glossary, fontsize=9.5, va="top", linespacing=1.55,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#bbbbbb"))
ax.text(10.5, -9.0, "statue", color="white", fontsize=10, ha="center")
ax.text(5.0, 3.6, "cubes already removed", color="#8a8a84", fontsize=9)
ax.text(-12.5, -12.6, "robot side", fontsize=10, color="#555555")
ax.annotate("", (-12.5, -13.2), (-9.0, -13.2), arrowprops=dict(arrowstyle="-|>", color="#555555"))

ax.set_xlim(-13, 14)
ax.set_ylim(-21.5, 14.5)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title("Side view of the chisel near its target cube", fontsize=13)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)
