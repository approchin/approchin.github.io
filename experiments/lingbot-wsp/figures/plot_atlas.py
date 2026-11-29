"""Plot official baseline task rates with source Wilson intervals."""

import csv

from plot_style import BLUE, EVIDENCE, GRID, MUTED, configure, save

configure()
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

with (EVIDENCE / "atlas" / "task_summary.csv").open(encoding="utf-8-sig", newline="") as src:
    rows = sorted(csv.DictReader(src), key=lambda row: (float(row["success_rate"]), row["task"]))

fig, ax = plt.subplots(figsize=(7.9, 16), layout="constrained")
ax.set_axisbelow(True)
ax.xaxis.grid(color=GRID, linewidth=0.7)
ax.set_yticks(range(len(rows)), labels=[row["task"].replace("_", " ") for row in rows], fontsize=9)
rates = [float(row["success_rate"]) for row in rows]
left = [max(0, rate - float(row["wilson95_lower"])) for rate, row in zip(rates, rows)]
right = [max(0, float(row["wilson95_upper"]) - rate) for rate, row in zip(rates, rows)]
ax.errorbar(rates, range(len(rows)), xerr=[left, right], fmt="o", markersize=3.8,
            color=BLUE, capsize=2, elinewidth=1)
for y, row in enumerate(rows):
    label = f'{row["successes"]}/{row["episodes"]}'
    ax.text(1.03, y, label, va="center", fontsize=8.7, color=MUTED)
ax.set_xlim(-0.025, 1.15)
ax.set_ylim(len(rows) - 0.3, -1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1], labels=None)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.set_xlabel("Original model success rate · Wilson 95% interval", labelpad=8)
save(fig, "atlas-by-task")
