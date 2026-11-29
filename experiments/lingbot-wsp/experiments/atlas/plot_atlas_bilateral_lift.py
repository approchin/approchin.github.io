#!/usr/bin/env python3
"""Plot measured lift and contact evidence from the original Atlas overlay."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_alarmclock_upstream import BLUE, ORANGE, style
from summarize import read_object, require


TASKS = {"pick_diverse_bottles": ("Mixed bottles", "o"), "pick_dual_bottles": ("Fixed pair", "s")}


def plot(data, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titleweight": "bold",
                         "axes.titlecolor": "#1D2D37", "axes.labelcolor": "#263640"})
    fig, (lift, contact) = plt.subplots(1, 2, figsize=(9.7, 3.7), layout="constrained")
    for task, (title, marker) in TASKS.items():
        values = data["tasks"][task]["episodes"]
        for success, color in ((True, BLUE), (False, ORANGE)):
            episodes = [row["measurements"]["sides"] for row in values if row["official_success"] is success]
            require(bool(episodes), f"No observed outcomes for {task}")
            label = f"{title} · {'Success' if success else 'Failure'}"
            lift.scatter([r["left"]["peak_point0_z_mm"] for r in episodes],
                         [r["right"]["peak_point0_z_mm"] for r in episodes], marker=marker, color=color,
                         label=label, s=29, alpha=.85, zorder=3)
            group = int(success) + (.15 if task == "pick_dual_bottles" else -.15)
            contact.scatter(group + np.linspace(-.045, .045, len(episodes)),
                            [r["left"]["closed_multifinger_actions"] for r in episodes],
                            marker=marker, color=color, s=29, alpha=.85, zorder=3)
    for line in (lift.axvline(890, color="#889BA5", linestyle="--"), lift.axhline(890, color="#889BA5", linestyle="--")):
        line.set_linewidth(.8)
    lift.set(title="A   Recorded functional-point peaks", xlabel="Left bottle peak height (mm)", ylabel="Right bottle peak height (mm)")
    lift.set_ylim(881, None)
    lift.legend(loc="center right", bbox_to_anchor=(0.98, 0.40), frameon=False, fontsize=8)
    contact.set(title="B   Left-gripper contact while closed", ylabel="Closed-command bilateral contact samples")
    contact.set_xticks([0, 1], ["Official failure", "Official success"])
    contact.set_xlim(-.38, 1.38)
    contact.set_ylim(-2, None)
    style(lift, "y")
    style(contact, "y")
    fig.savefig(output, dpi=250, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--overlay", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), "Choose a new figure path")
    plot(read_object(args.overlay), args.output)
