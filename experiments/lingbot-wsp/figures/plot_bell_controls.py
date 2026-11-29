"""Plot the eight arms on their common subset."""

import json

from plot_style import BLUE, EVIDENCE, GRAY, GRID, ORANGE, TEAL, configure, save

configure()
from matplotlib import pyplot as plt

summary = json.loads((EVIDENCE / "bell" / "results.json").read_text())["shared_subset"]
right = summary["right_only"]
subset = right["vs_original"]["pairs"]
reference = right["vs_original"]["reference_success"]
both = right["vs_proposed_on_same_subset"]["reference_success"]
rows = [("Bilateral edit", both, BLUE)]
for arm, label in [("right_only", "Right arm only"), ("left_only", "Left arm only")]:
    d = summary[arm]["vs_original"]
    assert (d["pairs"], d["reference_success"]) == (subset, reference)
    rows.append((label, d["comparison_success"], TEAL))
rows.append(("Original", reference, GRAY))
for arm, label, color in [
    ("reverse_readout", "Reversed", ORANGE),
    ("random_13", "Random 13", GRAY),
    ("random_29", "Random 29", GRAY),
    ("random_47", "Random 47", GRAY),
]:
    d = summary[arm]["vs_original"]
    assert (d["pairs"], d["reference_success"]) == (subset, reference)
    rows.append((label, d["comparison_success"], color))

fig, ax = plt.subplots(figsize=(7.2, 4.45), layout="constrained")
ax.set_axisbelow(True)
ax.xaxis.grid(color=GRID, linewidth=0.7)
ax.barh([label for label, _, _ in rows], [value for _, value, _ in rows],
        color=[color for _, _, color in rows], height=0.58)
for index, (_, value, color) in enumerate(rows):
    ax.annotate(str(value), (value, index), xytext=(6, 0), textcoords="offset points",
                va="center", fontweight="bold", color=color)
ax.invert_yaxis()
ax.set_xlim(0, subset + 3)
ax.set_xticks(range(0, subset + 1, 10))
ax.set_xlabel(f"Successful scenes on the common subset (n = {subset} per arm)", labelpad=9)
save(fig, "bell-controls")
