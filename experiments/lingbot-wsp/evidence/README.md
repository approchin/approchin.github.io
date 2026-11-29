# LingBot-VLA WSP evidence

This release covers RoboTwin evaluation of a frozen Bell weight edit, an original-model failure atlas, and earlier development experiments. Outcomes use the archived official task scorers. Each table keeps its own cohort and denominator.

| Evidence | Files |
| --- | --- |
| Independent Bell, 150 paired scenes and 540 official rollouts | [Verified aggregate](bell/independent_aggregate.json), [plotting data](bell/results.json), [pairing and BF16-noise audit](bell/pairing_audit.json), [contact progression](bell/mechanism/formal_contact_progression.json) |
| Earlier public Bell validation, 48 paired scenes | [Trial pairs](bell/mechanism/public48_trials.csv), [validation statistics](bell/mechanism/public48_validation_results.json), [contact transitions](bell/mechanism/public48_contact_transitions.json), [matched action channels](bell/mechanism/public48_matched_action_channels.json), [identical input audit](bell/mechanism/public48_identical_input_audit.json) |
| Original-model Randomized atlas, 1,050 scored scenes across 50 tasks | [Trials](atlas/trials.csv), [task counts and Wilson intervals](atlas/task_summary.csv), [failure cases](atlas/diagnostics/failure_cases.json), [query fingerprints](atlas/query_fingerprints.jsonl.gz), [physical diagnostics](atlas/diagnostics/all_50_tasks.json.gz), [source archive manifest](atlas/source_archives.json) |
| Historical Clean screen, one common scene per task | [50 scene pairs](development/clean50/trials.csv), [screen statistics](development/clean50/results.json) |
| Development and pending protocols | [Development summary](development/summary.json), [task-level Bell pilots](development/bell_pilots.json), [AlarmClock](development/alarmclock.json), [double bottle](development/bottle.json), [microwave](development/microwave.json), [hanging mug](development/hanging_mug.json), [hammer](development/hammer.json), [patch interactions](development/patch_interactions.json), [study statuses](protocols.json) |

## Independent Bell

The original and proposed policies each ran on 150 frozen held-out scenes. Each of the six controls ran on the same registered subset of 40 scenes. The original scored 120/150 and the proposed policy scored 144/150. Of the 30 original failures, the proposed policy repaired 24. The proposed policy preserved all 120 original successes in this cohort. The paired rate change was +16.0 percentage points, with a conservative exact 95% interval of +6.58 to +23.87 points and an exact two-sided McNemar p-value of 1.1920929 × 10⁻⁷.

The native audit verifies matched scene receipts, initial observations and shared BF16 noise. The primary comparison shared 351 query positions. Q1 motion analysis requires identical Q1 input and BF16 noise, at least four shared executed actions, and complete precontact geometry. This filter retained 51 pairs. Contact endpoints use samples at action ends. The official success latch can trigger during an internal physics step.

The released formal evidence consists of seed-free paired aggregates and verifier receipts. Detailed formal rollout records are held in the authenticated experiment archive. The separately released 48 public validation pairs have their own trial CSV with observed scene IDs, scores, contact milestones and source digests. In that earlier validation cohort the original scored 33/48 and the proposed policy scored 45/48.

## Original atlas and development

The original atlas includes 893 successes and 157 policy failures under official `demo_randomized` with `unseen` instructions. The task table covers 50/50 tasks and the trial table covers 1,050 of the 5,000 planned cases. Official preflight rejections and infrastructure errors have separate counters in [atlas/statistics.json](atlas/statistics.json). Per-trial rows retain the approved observed simulator seed, source digests and the original failure labels. The derived diagnoses preserve their sampling scope and include unclassified source labels.

`trial_id` joins original atlas trials, failure cases and query fingerprints. Each JSONL query stores the zero-based query index, episode timestep, the observed input hashes by modality, and the BF16 noise seed, tensor SHA-256, shape and dtype. The noise seed is encoded as a decimal string to protect exact 64-bit values in JSON readers. In Bell validation, `pair_id` identifies a common scene and SHA-256 values identify each arm's original score and physics records. Blank contact or success action indices denote an unreached endpoint.

The Clean screen used one matched development scene per task, yielding 43/50 original successes, 45/50 for V2, 44/50 for V3, and 46/50 for V4. The task-specific development files retain the negative AlarmClock, bottle, microwave and hammer findings. The historical Mug holdout file reports eight common scenes alongside the separate arm totals because each arm completed a different ten-scene list. The eligible sample, intervention type and measurement scope are recorded in each file.

The four-task Bell regression and the independent double-bottle evaluation are registered. [The protocol status file](protocols.json) records their public target counts and links to score evidence where it exists. The completed formal Bell, retrospective stress checks, historical development and registered cohorts each have their own evidence.

## Verify locally

Use Python 3.9 or newer. The verifier checks release hashes, Bell's paired counts and exact test, the contact and public validation cohorts, original atlas counts and Wilson intervals, the linked query fingerprints, and the historical Clean screen totals.

```bash
python3 -B verify.py
```

[PROVENANCE.json](PROVENANCE.json) lists release SHA-256 values and their input files or archive members. [SHA256SUMS](SHA256SUMS) verifies the released bytes.
