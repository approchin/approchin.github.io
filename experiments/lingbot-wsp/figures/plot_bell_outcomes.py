"""Plot both outcomes of every pair in the frozen Bell study."""

import json

from plot_style import BLUE, EVIDENCE, GRAY, GRID, ORANGE, TEAL, configure, save

configure()
from matplotlib import pyplot as plt

aggregate = json.loads((EVIDENCE / "bell" / "independent_aggregate.json").read_text())
effect = aggregate["native"]["effects"]["proposed"]["vs_original"]
paired = effect["paired_counts"]
rows = [
    ("Both succeed", paired["both_succeed"], BLUE),
    ("Repaired", paired["repaired"], TEAL),
    ("Regressed", paired["regressed"], ORANGE),
    ("Both fail", paired["both_fail"], GRAY),
]
total = sum(value for _, value, _ in rows)
assert total == effect["pairs"]
fig, ax = plt.subplots(figsize=(7.2, 4.45), layout="constrained")
ax.set_axisbelow(True)
ax.xaxis.grid(color=GRID, linewidth=0.7)
ax.barh([label for label, _, _ in rows], [value for _, value, _ in rows],
        color=[color for _, _, color in rows], height=0.52)
for index, (_, value, color) in enumerate(rows):
    if value == 0:
        ax.scatter(0, index, facecolors="white", edgecolors=color, s=29, zorder=4)
    ax.annotate(str(value), (value, index), xytext=(7, 0), textcoords="offset points",
                va="center", fontweight="bold", color=color)
ax.invert_yaxis()
ax.set_xlim(-3, total + 3)
ax.set_xticks(range(0, total + 1, 30))
ax.set_xlabel(f"Paired scenes (n = {total})", labelpad=9)
save(fig, "bell-outcomes")
