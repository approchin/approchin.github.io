#!/usr/bin/env python3
"""Render the paired action and prefix-intervention measurements."""

import argparse
import json
from pathlib import Path
import tarfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BLUE, ORANGE, GRAY, PURPLE = "#17657F", "#BD5321", "#42515A", "#735390"
LABELS = {(3300018, 3300029): "18 / 29 · Right", (3300037, 3300032): "37 / 32 · Left",
          (3300014, 3300013): "14 / 13 · Left", (3300006, 3300027): "06 / 27 · Failure control",
          (3300037, 3300024): "37 / 24 · Near-pose"}


def read_archive(path, member):
    with tarfile.open(path) as archive:
        matches = [m for m in archive if m.name.removeprefix("./") == member]
        if len(matches) != 1:
            raise ValueError(f"Missing unique report {member}")
        return json.load(archive.extractfile(matches[0]))


def style(axis, grid_axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#83929B")
    axis.grid(axis=grid_axis, color="#D8E0E4", linewidth=0.65, zorder=0)
    axis.tick_params(length=3, color="#83929B", labelcolor="#263640")
    axis.set_axisbelow(True)


def plot(cross, prefix, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9.5,
                         "axes.titleweight": "bold", "axes.titlecolor": "#1D2D37", "axes.labelcolor": "#263640"})
    fig = plt.figure(figsize=(9.8, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.17], width_ratios=[1, 1.2])
    trajectory = fig.add_subplot(grid[0, 0])
    contrasts = fig.add_subplot(grid[0, 1])
    cache = fig.add_subplot(grid[1, :])

    near = next(row for row in cross["pairs"] if row["group_kind"] == "near_pose_sensitivity")
    for codes, title, color in (([0, 0, 0, 0], "Success 24", BLUE), ([1, 1, 1, 1], "Rising failure 37", ORANGE)):
        values = next(i for i in near["responses"] if i["sources"] == codes)["tcp_relative_to_first_command_mm"]["left"]
        trajectory.plot(range(1, len(values) + 1), [xyz[2] for xyz in values], "o-", color=color,
                        linewidth=1.8, markersize=3.4, label=title)
    trajectory.set(xlabel="Common executed query commands", ylabel="TCP Z relative to command 1 (mm)", title="A   Near-pose left-arm pair")
    trajectory.legend(loc="lower left", frameon=False, fontsize=8)
    trajectory.axhline(0, linewidth=0.75, color="#83929B", zorder=1)
    style(trajectory, "y")

    for j, row in enumerate(cross["pairs"]):
        values = row["conditional_input_effects"]["images"]["native_other_cues_effects_mm"]
        y = [j + (i - 1.5) * 0.105 for i in range(4)]
        contrasts.hlines(j, min(values), max(values), color="#AEC0CA", linewidth=1.7)
        contrasts.scatter(values, y, color=BLUE if row["arm"] == "left" else ORANGE, s=22, zorder=3)
    contrasts.set_yticks(range(len(cross["pairs"])), [LABELS[(x["rise_seed"], x["comparator_seed"])] for x in cross["pairs"]])
    contrasts.invert_yaxis()
    contrasts.axvline(0, linestyle="--", color="#83929B", linewidth=0.9)
    contrasts.set(xlabel="Camera effect on late minus first Z (mm)", title="B   Four matched cue contrasts per pair")
    style(contrasts, "x")

    methods = (("direct_image_change", 0, BLUE, "Direct image change"),
               ("all_layers", -0.26, GRAY, "Whole prefix"),
               ("layers_0_to_17", -0.09, ORANGE, "Layers 0–17"),
               ("layers_18_to_35", 0.17, PURPLE, "Layers 18–35"))
    for method, offset, color, label in methods:
        points = [(i + offset, row["delta_from_native_mm"][method]) for i, row in enumerate(prefix["draws"])
                  if method in row["delta_from_native_mm"]]
        if points:
            x, y = zip(*points, strict=True)
            cache.scatter(x, y, label=label, color=color, s=25, zorder=3)
    cache.set_xticks(range(len(prefix["draws"])), [
        f"{row['rise_seed'] % 100:02d}/{row['comparator_seed'] % 100:02d} · {'C' if row['noise_source']==0 else 'R'}"
        for row in prefix["draws"]])
    cache.set(title="C   Transfer through the vision-language prefix", xlabel="Scene pair and noise source (C: comparison, R: rising failure)",
              ylabel="Change in late minus first Z (mm)")
    cache.axhline(0, linestyle="--", color="#83929B", linewidth=0.9)
    cache.legend(loc="best", frameon=False, ncols=2, fontsize=8)
    style(cache, "y")
    fig.savefig(output, dpi=250, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new figure path")
    plot(read_archive(args.cross, "observation_probe_result.json"),
         read_archive(args.prefix, "prefix_probe/prefix_probe_result.json"), args.output)
