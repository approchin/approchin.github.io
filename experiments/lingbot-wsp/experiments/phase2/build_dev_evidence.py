#!/usr/bin/env python3
"""Build a text brief and two head-camera contact sheets from Phase 1 dev runs."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "WSP/phase1/evidence/clean_unseen_seed0"
ROBOTWIN = ROOT / "execution/full_training/robotwin_eval_sources"
OUT = Path(__file__).resolve().parent / "dev_evidence"
DEVELOPMENT_SEEDS = range(100000, 100010)
ARM_START = {"left": 0, "right": 7}

SHEETS = {
    "matched_pair.jpg": (
        (100005, ((0, "start"), (50, "second observation"), (55, "success terminal"))),
        (100000, ((0, "start"), (50, "second observation"), (399, "last recorded"))),
    ),
    "repeat_failures.jpg": (
        (100001, ((50, "second observation"), (100, "third observation"), (399, "last recorded"))),
        (100006, ((50, "second observation"), (100, "third observation"), (399, "last recorded"))),
    ),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Case:
    directory: Path
    seed: int
    arm: str
    bell: str
    instruction: str
    success: bool
    queries: list
    actions: list

    @property
    def gripper(self):
        return ARM_START[self.arm] + 6

    def active(self, field, step):
        return self.actions[step][field][ARM_START[self.arm]:self.gripper + 1]


def load_case(seed):
    directories = list((RUN / "click_bell/rollouts").glob(f"*_seed{seed}_*"))
    if len(directories) != 1:
        raise ValueError(f"Expected one completed development rollout for scene {seed}")
    directory = directories[0]
    episode = read_json(directory / "episode.json")
    case = Case(
        directory, episode["actual_seed"], episode["scene_parameters"]["{a}"],
        episode["scene_parameters"]["{A}"], episode["instruction"],
        episode["official_success"], [], [],
    )
    if (case.seed, episode["task"], episode["setting"], episode["instruction_type"]) != (
        seed, "click_bell", "demo_clean", "unseen",
    ):
        raise ValueError(f"Unexpected development protocol in {directory.name}")
    with (directory / "trajectory.jsonl").open(encoding="utf-8") as trajectory:
        for line in trajectory:
            row = json.loads(line)
            if row["event"] == "policy_chunk":
                case.queries.append(row)
            elif row["event"] == "executed_action":
                case.actions.append(row)
    if (
        episode["step_limit"] != 400
        or len(case.actions) != episode["timesteps"]
        or [r["timestep"] for r in case.actions] != list(range(len(case.actions)))
        or [r["timestep"] for r in case.queries] != list(range(0, len(case.actions), 50))
        or len(case.queries) != episode["policy_queries"]
        or any(r["actions_returned"] != 50 or len(r["state"]) != 14 for r in case.queries)
        or any(len(r[field]) != 14 for r in case.actions for field in ("action", "actual_joint_state_after"))
        or [r["timestep"] for r in case.actions if r["official_eval_success"]]
        != ([len(case.actions) - 1] if case.success else [])
    ):
        raise ValueError(f"Incomplete or inconsistent development trajectory for scene {seed}")
    return case


def axis_ranges(case, field, start, end):
    return [(min(axis), max(axis)) for axis in zip(*(case.active(field, step) for step in range(start, end + 1)))]


def row_summary(case):
    end = len(case.actions) - 1
    actual = axis_ranges(case, "actual_joint_state_after", 50, end)
    command = axis_ranges(case, "action", 50, end)
    first_closed = next(
        step for step, row in enumerate(case.actions) if row["actual_joint_state_after"][case.gripper] < 0.2
    )
    return (
        f"| {case.seed} | {case.arm}/{case.bell.split('/')[-1]} | {'yes' if case.success else 'no'} | "
        f"{end + 1}/{len(case.queries)} | {first_closed} | {actual[-1][0]:.4f}–{actual[-1][1]:.4f} | "
        f"{max(hi - lo for lo, hi in actual[:6]):.4f} | {max(hi - lo for lo, hi in command[:6]):.4f} |"
    )


def format_vector(values):
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def delta(case, field, first, last):
    return [b - a for a, b in zip(case.active(field, first), case.active(field, last))]


def measured_deltas(cases):
    rows = []
    for case in cases.values():
        d = delta(case, "actual_joint_state_after", 49, 54)
        rows.append(f"| {case.seed} | {format_vector(d)} |")
    return "\n".join(rows)


def command_samples(cases):
    rows = []
    for seed in (100005, 100000, 100001, 100006, 100009):
        case = cases[seed]
        rows.append(f"| {seed} | 50–54 | {format_vector(delta(case, 'action', 49, 54))} |")
    late = cases[100009]
    rows.append(f"| {late.seed} | 250–258 | {format_vector(delta(late, 'action', 249, 258))} |")
    return "\n".join(rows)


def raw_envelopes(cases):
    rows = []
    for seed in (100005, 100000, 100001, 100006):
        case = cases[seed]
        end = len(case.actions) - 1
        ranges = axis_ranges(case, "action", 50, end)
        lows, highs = zip(*ranges)
        rows.append(f"| {case.seed} | 50–{end} | {format_vector(lows)} | {format_vector(highs)} |")
    return "\n".join(rows)


def matched_anchors(cases):
    rows = []
    for seed in (100005, 100000):
        case = cases[seed]
        end = len(case.actions) - 1
        for step in (49, 54, end) if end != 54 else (49, 54):
            requested = format_vector(case.active("action", step))
            measured = format_vector(case.active("actual_joint_state_after", step))
            rows.append(f"| {seed} | {step} | {requested} | {measured} |")
    return "\n".join(rows)


def make_prompt(cases, protocol):
    for relname in ("envs/click_bell.py", "envs/robot/robot.py", "envs/_base_task.py"):
        if sha256(ROBOTWIN / relname) != protocol["robotwin_file_sha256"][relname]:
            raise ValueError(f"RoboTwin source hash differs from the rollout protocol for {relname}")
    source = (ROBOTWIN / "envs/click_bell.py").read_text(encoding="utf-8")
    success_test = source[source.index("    def check_success(self):"):].strip("\n")
    instructions = "\n".join(f"- `{seed}` {cases[seed].instruction}" for seed in (100005, 100000, 100001, 100006, 100009))
    rows = "\n".join(row_summary(case) for case in cases.values())
    successes = sum(case.success for case in cases.values())
    failed = [case for case in cases.values() if not case.success]
    first_failure_close = [
        next(i for i, row in enumerate(case.actions) if row["actual_joint_state_after"][case.gripper] < 0.2)
        for case in failed
    ]
    last_failure_state = [axis_ranges(case, "actual_joint_state_after", 50, 399) for case in failed]
    six_failures_angular = [max(hi - lo for lo, hi in axis[:6]) for axis in last_failure_state]
    largest_failed_gripper = max(axis[-1][1] for axis in last_failure_state)
    late_actual = format_vector(delta(cases[100009], "actual_joint_state_after", 249, 258))
    return f"""# LingBot-VLA direct weight edit

Propose one bounded, reversible edit to the pretrained parameters for RoboTwin `click_bell`. An operator will apply it on Colab and compare against the original policy. All data here are Phase 1 development policy rollouts with official success labels.

## What the simulator scores

RoboTwin `{protocol['robotwin_git']}`, `demo_clean`, `unseen` instructions, Aloha–AgileX, 400 action steps. The target arm is chosen by the sign of the static bell's world x position. RoboTwin's official predicate uses the side-appropriate gripper flag (its stored normalized value `<0.2`) and a gripper–bell contact point near `bell.get_contact_point(0)`. The simulator checks the predicate during execution and returns early once successful.

Exact local source excerpt from `envs/click_bell.py`, SHA-256 matched to the Phase 1 run, also cross-checked against `envs/robot/robot.py` and `envs/_base_task.py`:

```python
{success_test}
```

The scripted expert approaches the top contact point with `pre_grasp_dis=grasp_dis=0.1`, closes the gripper, moves −0.045 m along world z, checks success, and moves +0.045 m.

## Repeated observations

Official success was {successes}/{len(cases)}. Six failures (three per arm) exhausted 400 steps and first closed at index {min(first_failure_close)}–{max(first_failure_close)}. Across failures at indices 50–399, the highest active-gripper value was {largest_failed_gripper:.4f} and the maximum measured arm-coordinate range was {min(six_failures_angular):.4f}–{max(six_failures_angular):.4f} rad per case. The command targets also stay near the attained pose. Head views show closed grippers near the bell. Hover, lateral miss and off-target contact remain plausible given the available data. `actual_joint_state_after` stores physical qpos for the arms and the simulator's normalized control state for the grippers. At each query `policy_chunk.state` stores the 14-vector of drive targets and gripper values. The logs omit TCP pose, collision points, force, raw RGB tensors and wrist footage.

Indices in the trajectory are zero-based. Steps/queries are counts. `p2p` is the maximum, over six active-arm coordinates, of each coordinate's max minus min over indices 50 through terminal, in rad. Because success terminates early, the comparison windows have different lengths.

| Scene | Active arm/asset variant | Official success | Steps/queries | First close idx | Actual grip min–max after idx 50 inclusive | Actual p2p rad | Target p2p rad |
| --- | --- | --- | --- | --- | --- | --- | --- |
{rows}

## Matched arm and object comparisons

100005, 100000, 100001 and 100006 share the right arm, `050_bell/base1` and initial policy state (zero joint drive targets and opening 1 for both grippers). Scene and instruction wording vary. 100005 succeeds after 55 steps and the other three time out. 100009 matches the arm, asset and exact instruction of 100005, and succeeds after 259 steps.

{instructions}

Measured delta from after idx 49 to after idx 54, in active-arm j1–j6 then gripper order. The rapid right-side success shows coordinated j3/j4 motion. The slower same-instruction success shows a smaller movement in the same coordinate directions here, then Δq {late_actual} from after idx 249 to after idx 258, when it succeeds. Some left-side failures also exhibit the early j3/j4 signs. Joint-space deltas across varied scenes do not establish a signed TCP correction.

| Scene | Measured delta, idx 49→54 |
| --- | --- |
{measured_deltas(cases)}

The corresponding command deltas are relative to the command immediately preceding the indicated range. These are in raw RoboTwin units. The same vector order is used throughout.

| Scene | Executed idx range | Target delta from preceding idx to last idx |
| --- | --- | --- |
{command_samples(cases)}

| Scene | Executed idx | Raw absolute target | Actual qpos and gripper value after execution |
| --- | --- | --- | --- |
{matched_anchors(cases)}

| Scene | Executed idx window | Observed raw target min per coordinate | Observed raw target max per coordinate |
| --- | --- | --- | --- |
{raw_envelopes(cases)}

`matched_pair.jpg` shows 100005 above 100000 at start, idx 50 and the last recorded frame. `repeat_failures.jpg` shows 100001 above 100006 at idx 50, 100 and 399. The recorder writes the cached head image before each action. Frames 0, 50 and 100 are query views. Frame 55 is the fresh success terminal after action idx 54. Failure frame 399 may show query 350. Use these frames for visual context.

## Released model and command path

Phase 1 executed `{protocol['checkpoint']}@{protocol['checkpoint_revision_expected_on_server']}` (generation 1, no depth), LingBot `{protocol['lingbot_git']}`, `deploy/lingbot_robotwin_policy_rep.py`, strict load and BF16 inference from FP32 tensors. Each query supplies head/left-wrist/right-wrist RGB, a 14-vector state and text, and returns a `[50,14]` chunk. The architecture paraphrases are from `WSP/phase1/模型结构.md` at LingBot `4eb34b7693a0565c67433f8fac9c59a2e67eb60b`. That audit matched the same tensor file on a newer revision with config changes. The Phase 1 pin governs execution.

- Qwen2.5-VL visual tower and language backbone encode a prefix. The audited preprocessing has three resized 224×224 RGB images at 64 tokens each and up to 72 text tokens, yielding `[B,264,2048]`. Per-layer prefix K/V is cached. The Qwen2 action expert is width 768, 36 transformer layers, with time-conditioned AdaRMSNorm and dense gated MLPs. Action attention sees the prefix and the action suffix. The suffix is one state token then 50 action tokens.
- The action flow starts with Gaussian noise shaped `[B,50,75]`. In each of the 10 denoising iterations the final normalized suffix hidden states, after removing the state token, have shape `[B,50,768]`. `model.action_out_proj` is shared across timesteps and solves `V_t = H_t @ W_out.T + b_out`. A compact representation of the released sign convention is `x_(t−1/N) = x_t − V_t/N`, from `t=1` to `0`. In this convention the training target velocity is `noise − clean_action`. The perturbed trajectory feeds subsequent denoising iterations. An output projection row acts on an instantaneous velocity, not directly on the final motor position.
- The exact checkpoint keys for projection tensors use these prefixes and the `.weight` / `.bias` suffixes:

| Key prefix | Weight shape | Bias shape |
| --- | --- | --- |
| `model.state_proj` | `[768,75]` | `[768]` |
| `model.action_in_proj` | `[768,75]` | `[768]` |
| `model.action_time_mlp_in` | `[768,1536]` | `[768]` |
| `model.action_time_mlp_out` | `[768,768]` | `[768]` |
| `model.action_out_proj` | `[75,768]` | `[75]` |

Action-transform mapping, zero-based:

| Semantics | Raw RoboTwin 14-vector | Normalized model 75-vector |
| --- | --- | --- |
| Left arm j1–j6 | 0–5 | 0–5 |
| Left opening | 6 | 14 |
| Right arm j1–j6 | 7–12 | 6–11 |
| Right opening | 13 | 15 |
| Padding | absent | 12, 13, 16–74 |

`robotwin_rep` uses absolute targets (`subtract_state=False`) and `bounds_99_woclip` from `assets/norm_stats/robotwin_all_new.json`. Per coordinate, `z = 2*(raw−q01)/(q99−q01+1e-6)−1`. The two deployed gripper action and state q01/q99 pairs are `0`/`0.9998`. Inverse opening is `0.4999005*(z+1)`. 0 is closed and 1 is open. Positive instantaneous gripper velocity decreases the trajectory coordinate under the negative integration step. Robot-side saturation explains how raw commands can be negative while the simulator gripper value is zero. Arm q01/q99 values are unavailable in this packet. The envelopes above are observed physical commands.

Phase 1 logs omit denoising noise, velocities and activations. Fixed-input probes can use cloned explicit noise with lower-level `sample_actions` or restore RNG before full server inference. The audited public `select_action` omits `noise` in its sampling call.

Primary provenance:

- Pinned RoboTwin success code: https://github.com/RoboTwin-Platform/RoboTwin/blob/{protocol['robotwin_git']}/envs/click_bell.py#L71-L89
- Deployment and normalization: https://github.com/Robbyant/lingbot-vla/blob/{protocol['lingbot_git']}/deploy/lingbot_robotwin_policy_rep.py and https://github.com/Robbyant/lingbot-vla/blob/{protocol['lingbot_git']}/assets/norm_stats/robotwin_all_new.json
- Reference flow and projection source: https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1444-L1495 and https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1744-L1828
- Local rollout readout: `WSP/phase1/evidence/clean_unseen_seed0/click_bell/rollouts/*/episode.json`, `trajectory.jsonl`, `video.mp4`. Architecture source audit: `WSP/phase1/模型结构.md`.

## Question for Astra

What single direct parameter edit would you actually apply first for this failure, given the existing successful behavior and incomplete contact evidence? Supply exact tensor key(s), zero-based slice(s), deterministic arithmetic and all needed numeric coefficients or a compact explicit patch. The edited tensors must run through the published policy with ordinary inputs and the unchanged simulator success predicate. No optimizer/training, extra inference-time controller, or environment change. Explain which evidence motivates the edit, what observation would falsify it, and the main risk to already successful cases. Present a testable hypothesis and calibrate confidence to the evidence.
"""


SWIFT = r"""
import AVFoundation
import CoreImage
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct Panel: Decodable {
    let index: Int
    let label: String
}
struct Row: Decodable {
    let video: String
    let frameCount: Int
    let panels: [Panel]
}
struct Sheet: Decodable {
    let path: String
    let rows: [Row]
}

let sheets = try JSONDecoder().decode([Sheet].self, from: Data(CommandLine.arguments[1].utf8))
let ci = CIContext(options: [.useSoftwareRenderer: true])
let cellWidth = 320, cellHeight = 240, gap = 10, labelHeight = 24
let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

func makeFrames(row: Row) async throws -> [Int: CGImage] {
    let asset = AVURLAsset(url: URL(fileURLWithPath: row.video))
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw NSError(domain: "Missing video track", code: 1)
    }
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
    ])
    reader.add(output)
    guard reader.startReading() else { throw reader.error ?? NSError(domain: "Video decode", code: 1) }
    let indices = Set(row.panels.map(\.index))
    var frames = [Int: CGImage](), index = 0
    while let sample = output.copyNextSampleBuffer() {
        if indices.contains(index), let buffer = CMSampleBufferGetImageBuffer(sample) {
            let image = CIImage(cvPixelBuffer: buffer)
            frames[index] = ci.createCGImage(image, from: image.extent)
        }
        index += 1
    }
    guard reader.status == .completed, index == row.frameCount, frames.count == indices.count else {
        throw reader.error ?? NSError(domain: "Video frames differ from the trajectory count", code: 1)
    }
    return frames
}

for sheet in sheets {
    let width = 3 * cellWidth + 4 * gap
    let height = sheet.rows.count * (cellHeight + labelHeight + gap) + gap
    let ctx = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                        bytesPerRow: 0, space: colorSpace, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    ctx.setFillColor(red: 0.05, green: 0.08, blue: 0.13, alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
    for (i, row) in sheet.rows.enumerated() {
        let frames = try await makeFrames(row: row)
        let y = height - (i + 1) * (cellHeight + labelHeight + gap)
        for (j, panel) in row.panels.enumerated() {
            let x = gap + j * (cellWidth + gap)
            ctx.draw(frames[panel.index]!, in: CGRect(x: x, y: y, width: cellWidth, height: cellHeight))
            let text = NSAttributedString(string: panel.label, attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName("Menlo" as CFString, 12, nil),
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(gray: 0.95, alpha: 1),
            ])
            ctx.textPosition = CGPoint(x: x, y: y + cellHeight + 7)
            CTLineDraw(CTLineCreateWithAttributedString(text), ctx)
        }
    }
    let target = URL(fileURLWithPath: sheet.path)
    let writer = CGImageDestinationCreateWithURL(target as CFURL, UTType.jpeg.identifier as CFString, 1, nil)!
    CGImageDestinationAddImage(writer, ctx.makeImage()!, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary)
    if !CGImageDestinationFinalize(writer) { throw NSError(domain: "Write JPEG", code: 1) }
}
"""


def make_sheets(cases):
    specs = []
    for name, rows in SHEETS.items():
        contents = []
        for seed, frames in rows:
            case = cases[seed]
            result = "success" if case.success else "timeout"
            contents.append({
                "video": str(case.directory / "video.mp4"),
                "frameCount": len(case.actions) + int(case.success),
                "panels": [
                    {"index": index, "label": f"{seed} {result} | f{index} {description}"}
                    for index, description in frames
                ],
            })
        specs.append({"path": str(OUT / name), "rows": contents})
    subprocess.run(["swift", "-", json.dumps(specs)], input=SWIFT, text=True, check=True)


def main():
    cases = {seed: load_case(seed) for seed in DEVELOPMENT_SEEDS}
    protocol = read_json(RUN / "run.json")["protocol"]
    prompt = make_prompt(cases, protocol)
    if len(prompt.encode("utf-8")) > 15000:
        raise ValueError("Evidence text exceeds its 15,000-byte limit")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompt.md").write_text(prompt, encoding="utf-8")
    make_sheets(cases)
    names = ["prompt.md", *SHEETS]
    manifest = {
        "prompt": names[0], "images": names[1:],
        "development_seeds": list(DEVELOPMENT_SEEDS),
        "files": {
            name: {"bytes": (OUT / name).stat().st_size, "sha256": sha256(OUT / name)}
            for name in names
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
