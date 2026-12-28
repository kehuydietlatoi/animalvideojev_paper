# VideoJev on AnimalKingdom — findings log

Running record of every experiment, updated after each step. Newest step last; the summary below is kept current.

Model: **VideoJev-4B** (HF checkpoint `ZhuYuhan/VideoJev-4B`, local `models/VideoJev-4B`), zero-shot — never trained on AnimalKingdom.
Hardware: 1× RTX 6000 Ada (48 GB). Env: `conda activate videojev && source VideoJev/scripts/env.sh`.

## Current best (action recognition, ACE held-out slice `test[520:1120]`, n=600)

| Configuration | score-mAP | F1 top-1 | F1 top-2 | Step |
|---|---|---|---|---|
| VideoJev, 2 fps, question only (baseline) | 0.284 | 0.165 | 0.244 | 7 |
| VideoJev, 2 fps + ACE arm-R playbook | 0.295 | 0.306 | 0.317 | 7 |
| VideoJev, adaptive 8 fps (<10 s), question only — **best mAP** | **0.312** | 0.199 | 0.270 | 9 |
| VideoJev, adaptive 8 fps + playbook — **best F1** | 0.300 | **0.331** | **0.338** | 10 |
| VideoJev, adaptive 8/4 fps, 140 official labels, **official test split (2,802 clips)** | 0.198 (head 0.439 / mid 0.143 / tail 0.157) | — | — | 11 |
| *Qwen3-VL-8B + playbook (ACE arm R, reference)* | n/a (no scores) | — | F1 0.352 (own label count) | 7 |

No single configuration wins both metrics: the playbook raises F1 (common actions), higher fps raises mAP and F1.
With playbook + adaptive 8 fps, VideoJev-4B is **statistically tied with Qwen3-VL-8B + playbook** on F1
(−0.014 [−0.044,+0.016] ns) at ~1/4 of the compute per clip.

---

## Step 1 — Setup and smoke test
- Cloned `MCG-NJU/VideoJev`; new conda env `videojev` (Python 3.12, torch 2.8.0+cu128, transformers 5.14.1).
  No `nvcc` on the host → prebuilt wheels: flash-attn 2.8.3, causal-conv1d 1.5.2.
- README demo reproduces the recorded output (interval [3,10] s; "A. Pasta.", p=0.9999).
- Speed: ~0.5 s/call warm; peak 10.2 GB for the demo; ~19 GB reserved during the long-context grounding eval. One GPU per video.

## Step 2 — Temporal grounding, AK-VG test split (official protocol)
3,749 queries / 812 videos, released defaults (4 fps, threshold 0.25). Script: `scripts/evaluate_hf.py`, manifest `manifests/grounding.jsonl`.

| Method | Trained on AK | R1@0.1 | R1@0.3 | R1@0.5 | R1@0.7 | mIoU |
|---|---|---|---|---|---|---|
| LGI (AK paper, Table 4) | yes | 50.84 | 33.51 | 19.74 | 8.94 | 22.90 |
| VSLNet (AK paper, Table 4) | yes | 53.59 | 33.74 | 20.83 | 12.22 | 25.02 |
| **VideoJev-4B** | **no** | **73.27** | **49.61** | **33.40** | **20.89** | **37.02** |

- Weakness: short segments (GT <5 % of video: mIoU 20.4; >40 %: 66.3). Predictions over-long (14.5 s vs 6.2 s GT).
- Threshold check on a 519-query **train** subset: 0.25 already ~optimal (all within ~0.5 mIoU) → no tuning applied.
  Endpoint rounding (`round_repair_clamp_v1`) barely matters. Offline re-decoder `sweep.py` reproduces saved intervals 100 %.

## Step 3 — 5-way action MCQ (custom protocol)
500 random AK action-recognition val clips; 1 GT action + 4 non-GT distractors. **71.6 %** (chance 20 %).
Hardest: Shaking Head 50 %, Attending 55 %, Flying 57 %, Sensing 61 %. Easiest: Moving 94 %, Swimming 93 %, Eating 92 %.
Not comparable to the AK mAP benchmark.

## Step 4 — Audit of the ACE/VACE "mAP"
ACE's `DataProcessor.evaluate_accuracy` uses the official `get_map` formula, but on **0/1 label sets** and, in online
mode, averaged over **windows of 10 clips**. With 0/1 scores AP = R·P + (1−R)·prevalence, so never predicting a class
still earns its prevalence. Reproduced on `results_v5_400samples` (run 20260506_115631) with ACE's own code:

| predictions | windowed (as ACE reports) | global, 400 clips |
|---|---|---|
| ACE online | 0.255 | 0.056 |
| ACE initial | 0.234 | 0.057 |
| predict nothing | 0.155 | 0.029 |
| random label | 0.163 | 0.036 |

→ The reported 0.057 → 0.255 gain is a metric artefact. (ACE's newer FINDINGS.md had independently moved to F1/EM.)
Script: `audit_ace_map.py`; output `runs/ace_map_audit.txt`.

## Step 5 — VideoJev on ACE's 400-clip set (`train_400_linux.jsonl`), per-class scores
All 139 ACE action names as options of one choice question; the head's raw per-option logits are the class scores
(no head change: VideoJev's `CosineDecisionHead` scores any option list). Verified identical to `predict_video` on 3 clips.

| scoring | mAP |
|---|---|
| raw logits, global (official AK method) | **0.289** |
| softmax probabilities, global | 0.260 |
| top-1 label set, global (ACE binary) | 0.087 |
| top-1 label set, windowed(10) (as ACE reports) | 0.251 |
| floor: predict nothing / random scores | 0.029 / 0.043 |

Raw logits beat softmax (softmax makes co-occurring actions compete). Caveat: train-split clips, 72 active classes.
Script: `ace_multilabel_test.py`; output `runs/ace_train_400_linux/`.

## Step 6 — Pulled ACE repo (newest state)
SSH key added; `feature/token-pruning` fast-forwarded to `226787e` (2026-09-22). Held-out pool = `test.jsonl[520:6096]`,
verified to align 5,576/5,576 (GT + family) with `eval_new/full_{A,R}.json` → VideoJev can be paired clip-for-clip with
the Qwen3-VL-8B arms. Playbook used: **arm R** (N23 routed + pruned birds) from
`runs_balanced/hier_seeded/…/step_150_playbook_split`, rendered with ACE's own `PlaybookManager` + `filter_items`
(5.7–6.1 k tokens per family, birds 16 k). Saved as `manifests/ace_R_playbooks.json`.
Note: ACE's label list has 139 labels; AK has 140 (`action_139` appears in 20 test GT rows; skipped for mAP, counted as a miss in F1).

## Step 7 — Playbook as text prefix for VideoJev (n=600, `test[520:1120]`)
Same video features, two forward passes: question only (VJ-A) vs arm-R playbook + question (VJ-R).
F1/EM use ACE's own `per_sample_f1`; VideoJev label set = its top-k actions.

| arm | F1 | EM | labels/clip | score-mAP |
|---|---|---|---|---|
| VJ-A top-1 / top-2 | 0.165 / 0.244 | 0.107 / 0.002 | 1 / 2 | 0.284 |
| VJ-R top-1 / top-2 | 0.306 / 0.317 | 0.177 / 0.023 | 1 / 2 | 0.295 |
| Qwen3-VL-8B A (zero-shot) | 0.230 | 0.128 | 1.71 | — |
| Qwen3-VL-8B R (playbook) | 0.352 | 0.170 | 2.92 | — |

Paired (20k bootstrap): VJ-R − VJ-A top-2 **+0.073 [+0.052,+0.094] SIG**, top-1 +0.141 SIG; every family improves
(reptiles +0.15, insects +0.10). VJ-A vs Qwen-A +0.014 ns (tie). VJ-R vs Qwen-R −0.035 [−0.065,−0.006] SIG.
score-mAP VJ-R − VJ-A +0.012 [−0.021,+0.034] **ns**.
Speed: ~0.95 s/clip/arm vs Qwen arm R ~10.6 s/clip.
Script: `ace_playbook_test.py`, `analyze_playbook.py`; output `runs/playbook_520_1120/`.

## Step 8 — Why the playbook moves F1 but not mAP
Label-set mAP (ACE `pooled_map`), same 600 clips: Qwen A 0.104 → R 0.074; VJ top-2 0.154 → 0.122. Both drop.
- VideoJev with the playbook concentrates on common actions: 85 → 80 distinct predicted classes, top-3 share 32 % → 38 %.
- Qwen with the playbook over-predicts: 2.92 labels/clip, all 139 classes used → low precision on rare classes.
F1 is dominated by frequent actions; mAP weights all 82 present classes equally → the playbook helps the head of the
distribution, not the tail.

## Step 9 — Higher frame rate (n=600, question only)
AK action clips are short (median 3.7 s, 86 % < 10 s, native 24 fps, 640×360, all have audio). At 2 fps with temporal
patch 2, a 4 s clip is only 4 model time steps. `prepare_video` handles any fps (exact time grid; resolution stays native).
2 fps rerun reproduces the saved baseline exactly (check on 3 clips).

| fps | score-mAP | F1 top-1 | F1 top-2 | Δ mAP vs 2 fps | Δ F1 top-1 vs 2 fps |
|---|---|---|---|---|---|
| 2 | 0.284 | 0.165 | 0.244 | | |
| 4 | 0.309 | 0.192 | 0.270 | +0.025 ns | +0.026 SIG |
| 8 | 0.309 | 0.200 | 0.272 | +0.025 SIG | +0.034 SIG |
| 12 | 0.304 | 0.204 | 0.277 | +0.020 ns | +0.038 SIG |
| **8 if < 10 s else 2** | **0.312** | 0.199 | 0.270 | **+0.029 [+0.011,+0.051] SIG** | +0.034 SIG |

F1 top-1 by clip length (2 → 12 fps): 0–2 s 0.152 → 0.225 (+48 %), 2–4 s 0.187 → 0.234, 4–8 s 0.183 → 0.211,
≥ 8 s no gain. First change that significantly raises mAP; generalises beyond the 2/4 fps the model was trained on.
Script: `fps_test.py`, `analyze_fps.py`; output `runs/fps_520_1120/`.

## Step 10 — Playbook × adaptive 8 fps (n=600, `test[520:1120]`)
Both arms (question only / arm-R playbook) re-run at 8 fps; "adapt8" = 8 fps for clips < 10 s (86 %), 2 fps otherwise
(2 fps scores from step 7). Reproducibility: 8 fps question-only scores identical to step 9 (max |diff| 0.0000).

| arm | score-mAP | F1 top-1 | EM top-1 | F1 top-2 |
|---|---|---|---|---|
| question, 2 fps | 0.284 | 0.165 | 0.107 | 0.244 |
| playbook, 2 fps | 0.295 | 0.306 | 0.177 | 0.317 |
| question, 8 fps (all clips) | 0.309 | 0.200 | 0.120 | 0.272 |
| playbook, 8 fps (all clips) | 0.304 | 0.330 | 0.183 | 0.339 |
| question, adapt8 | **0.312** | 0.199 | 0.120 | 0.270 |
| playbook, adapt8 | 0.300 | **0.331** | **0.183** | **0.338** |
| Qwen3-VL-8B + playbook (arm R) | — | — | 0.170 | 0.352 (own label count) |

Paired differences (F1: 20k bootstrap; mAP: 1k bootstrap):
- 8 fps still helps **with** the playbook: F1 top-1 **+0.025 [+0.008,+0.043] SIG**, top-2 +0.021 SIG; mAP +0.004 ns.
- Playbook still helps **at** 8 fps: F1 top-1 +0.132 SIG, top-2 +0.068 SIG; mAP −0.013 [−0.033,+0.021] ns.
- Both vs baseline (question, 2 fps): F1 top-1 **+0.166 [+0.134,+0.198] SIG** (0.165 → 0.331, ×2.0), top-2 +0.094 SIG; mAP +0.016 ns.
- vs Qwen3-VL-8B + playbook: F1 top-2 −0.014 [−0.044,+0.016] **ns**, top-1 −0.021 ns, EM top-1 +0.013 ns
  → the step-7 gap (−0.035 SIG) is closed; the two are now statistically tied.

F1 top-1 by clip length:

| duration | n | question 2 fps | playbook 2 fps | question adapt8 | playbook adapt8 |
|---|---|---|---|---|---|
| 0–2 s | 149 | 0.152 | 0.244 | 0.205 | 0.248 |
| 2–4 s | 166 | 0.187 | 0.311 | 0.231 | **0.359** |
| 4–10 s | 201 | 0.179 | 0.318 | 0.206 | **0.352** |
| ≥ 10 s | 84 | 0.112 | 0.377 | 0.112 | 0.377 (2 fps by rule) |

Observations:
- The two effects add on F1 for 2–10 s clips (+0.04–0.05 over playbook alone). In the shortest clips (< 2 s) the
  playbook alone already captures most of what 8 fps adds (0.244 → 0.248).
- mAP: adding the playbook at 8 fps slightly lowers mAP (ns) — consistent with step 8 (playbook concentrates on
  common classes). Best mAP stays question-only + adapt8.
- Cost: run took 1,868 s for both arms on 600 clips (~1.6 s/clip/arm at 8 fps, playbook arm the larger share).
Script: `ace_playbook_test.py 520 600 8 AR`, `analyze_combo.py`; output `runs/playbook_520_1120_fps8/`.

## Assessment after step 10 (2026-11-08)

**What is solid**
1. *The playbook transfers across models.* It was learned entirely by a Qwen loop, yet as a plain text prefix it
   doubles VideoJev's F1 top-1 and helps every family — a model that never generates text and was trained on short
   questions. Suggests the playbook encodes model-agnostic animal-behaviour knowledge, not Qwen prompt tricks.
   Candidate claim for the VACE paper ("portable playbooks"), worth testing deliberately.
2. *The fps gain is real and mechanistic.* At 2 fps a typical 4 s clip is ~4 model time steps. The gain sits exactly
   where that limit binds (short clips), vanishes where it does not (≥ 10 s), and needs no training. The 2 fps default
   suits long-video benchmarks and is wrong for this dataset.

**The real open problem is the long tail, not accuracy.** Every fix raised F1; only higher fps moved mAP, and the
playbook pulls mAP slightly down. Both VACE and VideoJev improve on common actions (keeping_still, sensing, moving)
and stay weak on rare ones. VACE's headline numbers (via ACE FINDINGS.md) are likely bounded by the same thing.

**Treat "tied with Qwen" as provisional**
- One 600-clip slice; several variants compared on it (adapt8 vs fixed 8 fps barely differ, so low risk, but real).
- Unequal decision rules: VideoJev forced to exactly 1–2 labels, Qwen chooses its own count (2.92). Cuts both ways.
- score-mAP ≈ 0.31 looks close to supervised X3D in the AK paper (25–30) but is **not comparable**: only 82 classes
  present in 600 clips inflates small-sample mAP; needs the full test split.

**Strategic option for VACE:** VideoJev as the generator — real per-class scores (fixes the mAP problem natively),
~10× faster (more online iterations per hour), training-free compatible. Catch: the Reflector reads the generator's
reasoning text and VideoJev produces none → realistic version is a hybrid (VideoJev scores, Qwen reflects). Design
decision for the author, not something to run blind.

**Planned next steps**
1. Variable label count: score cut-off tuned on `test[0:520]` (clips already consumed by ACE's evolution) → fair F1/EM vs Qwen. Offline.
2. Class-frequency correction for rare classes, tuned on the same clips. Offline.
3. Confirm the final configuration on the full test split before claiming anything.

## Step 11 — Paper-comparable mAP on the official test split (stopped at 2,802 / 6,096 clips)
Protocol: official AK action-recognition test split, 6,096 clips (= AK `val.csv` = ACE `test.jsonl`; verified identical
clip set and label ids). All **140 official action names** (`df_action.xlsx`, incl. index 139 "Yawning" missing from ACE's
list) as options; GT from official label indices. Question only, adaptive fps (8 fps if clip < 10 s, else **4 fps** — user choice 2026-11-08; step 9 showed no gain from higher fps on ≥ 8 s clips, 4 fps chosen as a middle ground),
raw logits as class scores, official SlowFast `get_map`, plus head (17) / middle (29) / tail (94) classes as in the paper.
Script: `map_test.py`, `analyze_map.py`; output `runs/map_official_adapt8/`.

Reference — AK paper Table 2 (supervised, trained on AK train split; mAP %):

| Loss | Method | Overall | Head | Middle | Tail |
|---|---|---|---|---|---|
| CE | I3D | 16.48 | 46.39 | 20.68 | 12.28 |
| CE | SlowFast | 20.46 | 54.52 | 27.68 | 15.07 |
| CE | X3D | 25.25 | 60.33 | 36.19 | 18.83 |
| Focal | X3D | 28.85 | 64.44 | 39.72 | 22.41 |
| LDAM-DRW | X3D | 30.54 | 62.46 | 39.48 | 24.96 |
| EQL | X3D | 30.55 | 63.33 | 38.62 | 25.09 |

(I3D/SlowFast with Focal/LDAM-DRW/EQL: 22.4–26.5 overall — full table in the paper.)

**Result on 2,802 / 6,096 clips (46 %).** The run was cut at 2,779 clips when the Claude Code session ended; a
resume attempt the user then declined had already added 23 clips (same settings) before stopping. User decided not to
re-run; results below are on these 2,802 clips. test.jsonl is sorted by random-looking clip IDs, so the subset is
effectively a random sample (family shares match the full split within 1.2 points). 2,378 clips at 8 fps, 424 at 4 fps.
107 of 140 classes have positives in the subset (all 17 head, all 29 middle, 61 of 94 tail).

| | Overall | Head | Middle | Tail |
|---|---|---|---|---|
| **VideoJev-4B, zero-shot (this run)** | **19.79** | 43.89 | 14.31 | **15.68** |
| I3D, CE (supervised) | 16.48 | 46.39 | 20.68 | 12.28 |
| SlowFast, CE (supervised) | 20.46 | 54.52 | 27.68 | 15.07 |
| X3D, CE (supervised) | 25.25 | 60.33 | 36.19 | 18.83 |
| X3D, EQL (best in paper) | 30.55 | 63.33 | 38.62 | 25.09 |
| floor: predict nothing / random scores | 1.95 / 2.11 | | | |

Per family mAP: sea animals 49.9 (n=22), fish 45.5 (62), amphibians 37.7 (214), mammals 35.3 (340), insects 30.0 (253),
reptiles 29.8 (404), **birds 17.0 (1,507)**.

Reading:
- With no AK training, VideoJev lands between supervised I3D and SlowFast (CE) overall; ~5.5 points below X3D-CE and
  ~11 below the best long-tail-loss model.
- Its profile is the opposite of the supervised models: **tail 15.7 beats I3D and SlowFast** (and is close to X3D-CE
  18.8), while **head 43.9 and middle 14.3 are below every supervised model**. Supervised models learn the dataset's
  frequent-class annotation conventions from 24k training clips; a zero-shot model cannot, but it is not starved of
  rare-class data the way they are.
- Birds (55 % of clips) are the weakest family and pull the overall number down.
- The 600-clip slice gave 0.31 (steps 9–10); 0.198 here confirms the small-sample inflation warned about in the
  step-10 assessment (82 vs 107 active classes; also 139 vs 140 labels).

Caveats: partial split; mAP on the full 6,096 clips will differ somewhat (33 more tail classes enter). The paper's
numbers are single runs on the full split. Raw logits from a model never trained for multi-label output.

## Note (2026-11-09) — SOTA context and a correction
**Supervised state of the art on AK action recognition is far higher than the 2022 paper baselines** (all trained on
the AK train split; self-reported, not independently re-verified): MSQNet (2023) 73.1 mAP; ARTEMIS (2025) 79.82;
DARTEMIS (distilled, 2025) 77.3; ARTEMIS2 (2026) 82.4. VideoJev zero-shot (19.8, step 11) is ~4× below — the gap is
essentially "trained on AK vs not". Common thread of these models: vision-language features + label/species text
queries + a multi-label head trained with BCE on AK.

**Correction to the step-10 plan, item 2:** class-frequency (logit) adjustment adds a per-class constant to every
clip's score. Per-class AP depends only on the ranking of clips *within* a class, so this **cannot change mAP**. It
only changes which labels enter a top-k / thresholded label set (F1/EM). Kept as an F1 tool, dropped as an mAP tool.

## Literature scan (2026-11-09) — directions for improving VideoJev
Web search; most items checked at abstract / summary level only, numbers are the authors' own. Mapped to VideoJev parts.

From the VideoJev paper itself (arXiv 2610.18615): head = 512-d cosine scorer on `<|option_end|>` / `<|decide|>` tokens,
final MLP removed; losses BCE + 2·soft-IoU (grounding), CE with option permutation (QA); two-stage training (head on 30 %
of videos, then backbone+head). Ablations: soft-IoU +4.6 mIoU; direct readout beats an AR model on the same data
(+1.3 mIoU / +1.9 QA). Stated limitations: miscalibration (ECE 8.65 pts at 4B), only grounding + MCQ — **action
recognition named as future work**, streaming, small-object counting. Suggests a planner proposing candidates for
VideoJev to score (maps onto VACE: curator proposes, VideoJev scores).

| Direction | Representative work | Fit to our findings |
|---|---|---|
| Read decisions from hidden states / middle layers | Park et al. 2509.23782 (probe > generated answer); classification-head fine-tuning 2607.03801; Wiegreffe et al. ICLR'25 (answer localised in middle layers); NoVo ICLR'25 (head-norm voting, training-free) | Supports VideoJev's design; suggests a multi-layer readout head (cheap to train) |
| Pre-LLM video token compression, training-free | V-CAST 2603.27650 (FlashAttention-compatible); KiToke 2604.03414; ForestPrune 2603.22911; unified spatiotemporal 2603.21957; HieraVid 2604.01881; ShaRP 2512.05385 | Lets us push short clips to 16–24 fps at fixed cost (step 9). Must avoid attention-score methods: VideoJev runs FlashAttention 2 |
| Motion-aware frame selection | "Static or Dynamic" EMNLP'25 (key + delta frames); Q-Frame 2506.22139, Q-Gate 2604.17422, HFS 2512.11534 (long-video oriented) | Key+delta frames target fast actions; the others are aimed at long videos, less relevant to ~4 s clips |
| Temporal grounding readout | TG-Head attention cues 2605.21954 (training-free); output-paradigm study (continuous boundary decoder); EVIDENT 2605.26104 (entity-grounded per-frame adapter, cross-domain) | Over-long spans (step 2); animals are a domain shift |
| Long-tail multi-label | DP-VLPA AAAI'26 (LLM-generated tail-aware class descriptions); HP-DVAL (class-weighted DB loss); Tang et al. 2511.20641 (CLIP-style single-label matching is a poor fit for multi-label) | Matches step 5 (softmax < raw logits) and the head/middle weakness (step 11); tail-aware descriptions are a training-free test |
| Motion encoder | V-JEPA 2 2506.09985 (77.3 SSv2, motion-strong); V-JEPA 2.1 (2026); SV3.3B 2507.17844 (V-JEPA 2 → LLM via linear projection); VL-JEPA / Action100M (zero-shot action recognition) | Hardest actions are motion; second encoder needs training |
| Calibration | temperature scaling 2505.03788; sample-specific temperature (CalAttn); bilevel calibration 2608.07419 | Needed for a variable label count (thresholds) |
| Audio-visual | MAviS 2603.07294 (animal multimodal incl. vocalisation tasks); Crab+ 2603.04128 (AV-LLM incl. action recognition); hallucination caution 2604.02605 | Vocal actions; all AK clips have audio |

Not verified: the Jev-family names in the paper's related work (JevLite, PixelJev, …) could not be found online;
TypeSafe AI's Jev (Sept 2026) is a commercial typed-decision model.

**Recommended order (from the scan + our results)**
1. Training-free, testable now on the 600-clip slice:
   (a) pre-LLM token compression (V-CAST-style, FlashAttention-compatible) to run short clips at 16–24 fps;
   (b) LLM-generated tail-aware action descriptions as options (DP-VLPA idea);
   (c) score calibration + variable label count (temperature / threshold tuned on `test[0:520]`).
2. Cheap training: multi-layer (middle-layer) readout head + class-weighted DB / asymmetric loss.
3. Larger projects: V-JEPA 2.x motion encoder fused into the backbone; then an audio branch.

**Sources**
- VideoJev: https://arxiv.org/abs/2610.18615 · https://arxiv.org/html/2610.18615v1
- Hidden-state readout: https://arxiv.org/html/2509.23782v3 · https://arxiv.org/pdf/2607.03801 ·
  https://proceedings.iclr.cc/paper_files/paper/2025/file/db6461eaf0eaeaad1d9c4a70e4818cbd-Paper-Conference.pdf ·
  https://www.besthub.dev/articles/readout-bottleneck-llms-know-answers-but-fail-to-output-them-d9fa95d945d1 ·
  https://www.arxiv.org/pdf/2407.15018 · https://www.alphaxiv.org/abs/2605.01846.md · https://cs.hse.ru/mirror/pubs/share/1098027743
- Token compression: https://arxiv.org/html/2603.27650v1 · https://www.alphaxiv.org/abs/2604.03414 ·
  https://www.emergentmind.com/papers/2603.22911 · https://arxiv.org/html/2603.21957 · https://www.alphaxiv.org/abs/2604.01881 ·
  https://arxiv.org/html/2512.05385v2 · https://ojs.aaai.org/index.php/AAAI/article/view/37805 · https://www.alphaxiv.org/abs/2602.19870.md
- Frame selection: https://preview.aclanthology.org/dashboard/2025.emnlp-main.545.pdf · https://arxiv.org/html/2506.22139v2 ·
  https://www.emergentmind.com/papers/2604.17422 · https://www.emergentmind.com/papers/2512.11534 · https://arxiv.org/pdf/2607.00983
- Temporal grounding: https://arxiv.org/html/2605.21954 ·
  https://www.themoonlight.io/review/how-should-video-llms-output-time-an-analysis-of-efficient-temporal-grounding-paradigms ·
  https://www.alphaxiv.org/abs/2605.26104
- Long-tail multi-label: https://underline.io/lecture/141259-dual-phase-visual-language-pretraining-and-adaptation-for-long-tailed-multi-label-recognition ·
  https://arxiv.org/html/2511.20641v1 ·
  https://www.themoonlight.io/review/dual-view-alignment-learning-with-hierarchical-prompt-for-class-imbalance-multi-label-classification ·
  https://arxiv.org/html/2305.04536v2 · https://ojs.aaai.org/index.php/AAAI/article/view/40116/44077 ·
  https://ojs.aaai.org/index.php/AAAI/article/view/37600/41562 · https://aclanthology.org/2024.alvr-1.3.pdf · https://arxiv.org/pdf/2408.08125v1
- Motion encoders: https://arxiv.org/html/2506.09985v1 · https://bdtechtalks.com/2026/03/23/v-jepa-2-1/ ·
  https://www.arxiv.org/pdf/2507.17844 · https://www.emergentmind.com/topics/v-jepa-2
- Calibration: https://arxiv.org/pdf/2505.03788 · https://arxiv.org/pdf/2608.07419 ·
  https://www.themoonlight.io/review/unveiling-uncertainty-a-deep-dive-into-calibration-and-performance-of-multimodal-large-language-models ·
  https://www.alphaxiv.org/abs/2608.29974.md ·
  https://en.papernotes.org/ICCV2025/multimodal_vlm/calibrating_mllm-as-a-judge_via_multimodal_bayesian_prompt_ensembles/
- Audio-visual: https://arxiv.org/pdf/2603.07294v1 · https://arxiv.org/html/2603.04128v1 · https://arxiv.org/html/2605.09152v1 ·
  https://www.alphaxiv.org/abs/2503.09321.md · https://arxiv.org/html/2604.02605
- Jev (TypeSafe AI): https://letsdatascience.com/news/typesafe-ai-launches-jev-decision-model-889a38c0 ·
  https://www.opentrain.ai/papers/evaluating-and-benchmarking-the-system-one-model-jev--arxiv-2609.37647/ ·
  https://hatchworks.com/blog/gen-ai/system-one-models-jev/

## Step 12 — Phase 1: frozen splits + shared eval (2026-11-19)
Plan: `videojev/PLAN.md` (head-only open-vocab scorer; settled in a grilling session).
Script `phase1_splits.py` → `manifests/phase1/` (seed 0, frozen; summary in `summary.json`):
- **train 21,587 / val 2,417** from the official AK train (24,004 clips) by iterative multi-label stratification
  (~10.07 % val; median per-class val share 9.97 %). Every class with ≥5 clips has ≥1 val positive
  (2 classes needed a single clip moved). Val covers 118 classes, test 127, train all 140. Mean labels/clip 2.17 / 2.15 / 2.12.
- **test 6,096** = official AK test (val.csv). Final numbers only; the step-11 test number and the fps rule picked on
  `test[520:1120]` are now treated as exploratory.
- **Unseen-class splits** (`unseen_seed{0,1,2}.json`): 35 classes each (4 head / 7 middle / 24 tail), drawn from the
  113 classes with ≥1 train, val and test positive. Strict protocol: held-out names never in training prompts.
  Held-out head classes: s0 Chirping/Jumping/Moving/Sensing; s1 Attacking/Landing/Running/Sensing;
  s2 Flapping/Flying/Keeping still/Running. **Open issue:** clips whose labels are ALL unseen would become all-negative
  training clips — 4,600 (s0) / 2,419 (s1) / 2,875 (s2) of 21,587. Keep vs drop not yet decided.
`metrics.py`: official per-class `get_map` + head/mid/tail, per-clip F1 at a val-tuned global threshold (top-1 kept if
nothing passes), F1 top-1/top-2, seen/unseen/harmonic mAP. Check: reproduces step 11 exactly on the saved test scores
(mAP 19.79; head 43.89 / mid 14.31 / tail 15.68).
`zs_val.py` + `analyze_phase1.py`: zero-shot on val, fps ∈ {2,4,8} × 2 candidate orders (canonical, fixed random
permutation), features shared across orders, ~2.1 s/clip. First 3 clips: per-clip logit correlation between orders
only 0.83–0.88. Results below when the run finishes.

### Step 12 results — zero-shot VideoJev-4B on the frozen val split (2,417 clips, 118 active classes)
Run 12:17–14:31 (~3.4 s/clip for 3 fps × 2 orders), restarted twice by hand after a desktop logout killed tmux,
then supervised by `watch_zs_val.sh` (no restarts). Output `runs/phase1_zs_val/{scores.jsonl,metrics.json}`.

| fps | order | mAP | head | middle | tail | F1 top-1 | F1 top-2 | F1 @thr |
|---|---|---|---|---|---|---|---|---|
| 2 | A (index) | 17.96 | 40.51 | 17.45 | 12.90 | 0.200 | 0.248 | 0.253 |
| 4 | A | 20.63 | 41.76 | 18.59 | 16.50 | 0.212 | 0.256 | 0.264 |
| 8 | A | **21.41** | 42.79 | 19.45 | **17.18** | 0.214 | 0.263 | 0.270 |
| 8 | B (random perm.) | 19.51 | 42.85 | 18.71 | 14.38 | 0.197 | 0.236 | 0.256 |
| 8 | mean of A,B | 21.39 | **43.37** | **19.65** | 16.94 | **0.223** | **0.265** | **0.277** |
(F1 @thr here is tuned on val itself → optimistic; it becomes the threshold applied to test.)

**fps (now chosen on val, not test):** higher is better in both duration bins. Clips <10 s (84.5 %): 2/4/8 fps =
19.3 / 22.0 / 22.6 mAP. Clips ≥10 s: 32.8 / 34.4 / 34.6 (4 vs 8 tied). → Rule **8 fps if <10 s, else 4 fps** — the
same rule as step 11, now justified on val; 8 fps on long clips buys +0.2 mAP for ~2× tokens.

**Candidate order matters a lot per clip:** median per-clip Spearman between orders 0.78 (10th pct 0.66); the top-1
class agrees on only **49.6 %** of clips. mAP A − B = +1.9 (bootstrap CI includes 0), mostly from tail (17.2 vs 14.4).
**Primacy bias (withdrawn 2026-12-09, see correction below):** the top-1 class sits in the first 20 of 140 positions on 33 % (A) / 37 % (B) of clips (14 % expected);
under the random order B this cannot be explained by which classes come first. Averaging the two orders keeps mAP and
gives the best F1.
**Correction (2026-12-09): primacy-bias claim withdrawn, removed from the paper.** It can no longer be traced to the
original experimental result. (1) The 33 % for order A is not reproduced from the saved scores
(`runs/phase1_zs_val/scores.jsonl`, adaptive fps); recomputing gives 32.4 %. The 37 % for order B is reproduced (37.1 %).
No saved script or metrics file holds the first-20 rate (`analyze_phase1.py` does not compute it). (2) The 14 % reference
(20/140) only holds if every clip gets its own random order. Orders A and B were each the same for all clips, so the first
20 positions always hold the same 20 classes, and the rate also depends on how frequent those classes are; the sentence
"under the random order B this cannot be explained by which classes come first" does not follow. A correct reference was
not recorded. What still stands: the top-1 agrees between orders on only 49.6 %, which is enough to justify averaging
orders. To restore the claim: compute the first-20 rate on the val_o3 cache (a different random order per clip, so 14 %
is the right reference) and save it with the script.
→ **Caching decision (per PLAN rule): cache ~3 shuffled orders**, train the head on shuffled orders, average orders
at eval. Disk conflict: 3 orders × ~17 GB for the main cache, plus the strict unseen caches (3 seeds) would exceed
the 163 GB free if each also gets 3 orders — open decision.
**Decisions after step 12 (2026-11-19):** (1) disk-light caching: one cached name order per training clip, a different
random permutation per clip (~16 GB); val/test cache 2–3 orders and average; unseen-seed caches built one at a time.
(2) Unseen runs **drop** train clips whose labels are all unseen: `manifests/phase1/unseen_seed{s}_train.jsonl` keeps
16,987 / 19,168 / 18,712 clips (seeds 0/1/2) with seen-only labels. Main train/val/test manifests unchanged (md5-checked).

## Step 13 — Feature cache for head-only training (started 2026-11-19 16:23)
VideoJev-4B scorer (from `models/VideoJev-4B/modeling_videojev.py`): the last decoder layer is attention-only (MLP
removed); `CosineDecisionHead` takes the final hidden state at each `<|option_end|>` (keys, `k`: 2560→512) and at
`<|decide|>` (query, `q`: 2560→512), L2-normalises, logit = 10·cos + scalar bias, all in fp32.
`cache_feats.py` wraps the head to capture exactly those inputs and stores per clip: `options` [140, 2560] in canonical
class order, `decide` [2560], the permutation shown, live logits, fps (fp16 memmaps, resumable).
Name order: a different seeded random permutation per clip (per order index) — the disk-light decision after step 12.
Smoke test (20 val clips × 2 orders): `check_cache.py` recomputes the head from checkpoint weights on the cached
states → |Δlogit| max **0.0000**, top-1 agreement 100 % (bf16 states are exact in fp16). ~1.5 s/clip for 2 orders.
Runs (detached `run_cache.sh`, log `runs/cache.log`): train 21,587 clips × 1 order (~15.5 GB), then val 2,417 × 3
orders (~5.2 GB), each auto-verified with `check_cache.py`. Test set not cached yet (final runs only).

## Step 14 — Head-only training script (2026-11-19)
`train_head.py`: trains on the step-13 cache. `--head jev` = VideoJev `CosineDecisionHead` (q/k 2560→512, 10·cos +
shared scalar bias), init from VideoJev-4B (`--init random` = ablation); `--head linear` = fixed 140-way classifier on
the `<|decide|>` state (baseline; cannot score new names). `--loss bce|asl` (ASL γ−=4, γ+=0, clip 0.05). VideoJev
stage-1 schedule (AdamW 3e-4, wd 0.01, clip 1.0, 5 % warm-up, cosine to 10 %), batch 64, 10 epochs, best epoch by
val mAP (val = 3 cached orders averaged). Checks on the partial cache: epoch-0 head reproduces the live zero-shot
logits exactly (0.4017 = 0.4017 on the same 100 clips); all 4 variants train (loss ↓, mAP ↑). Smoke numbers not
meaningful (300 train / 100 val clips).
`run_step5.sh` (detached) waits for `cache/ALL_DONE`, then runs A_bce, A_asl, A_bce_randinit, linear_bce, linear_asl
and writes a summary table to `runs/step5.log`.
**Step 13 incident (2026-11-19 21:46 → fixed 2026-11-20 00:10):** caching crashed at 20,800/21,587 train clips on a
corrupt video (`ZAKHHVKA`, h264 "missing picture in access unit"); the 4 retries hit the same clip and the runner
stopped, so step 5 never started. Fix: `cache_feats.py` now skips unreadable videos and lists them in
`cache/<split>/bad.json` (excluded from training); `run_cache.sh` counts done + bad as complete. Relaunched
both runners at 00:10; cached clips were kept (resumed from 20,800). Train = 21,586 usable clips (1 dropped).

## Step 15 — First head-only results on val (2026-11-20 01:44–02:20)
Caches complete and verified (|Δlogit| 0.0000 on 200 clips each): train 21,586 × 1 order (1 corrupt clip skipped),
val 2,417 × 3 orders. Zero-shot from the val cache (3 random orders averaged): mAP 21.1 (step 12: 21.4 index order).
Each head run takes ~25 s (10 epochs) on the cache. Val mAP (best epoch; val = 3 orders averaged; 118 active classes):

| run | epochs / lr | mAP | head | middle | tail | F1 top-1 | F1 @thr |
|---|---|---|---|---|---|---|---|
| zero-shot (no training) | – | 21.1 | 43.0 | 19.0 | 16.8 | 0.226 | – |
| A: Jev head, BCE | 10 / 3e-4 | 33.3 | 61.1 | 42.7 | 23.2 | 0.468 | 0.550 |
| A: Jev head, ASL | 10 / 3e-4 | 30.3 | 58.2 | 37.7 | 20.9 | 0.456 | 0.529 |
| A: Jev head, BCE, random init | 10 / 3e-4 | 34.9 | 63.2 | 46.1 | 24.1 | 0.474 | 0.557 |
| A: Jev head, BCE | 40 / 3e-4 | 39.5 | 69.1 | 54.2 | 27.0 | 0.483 | 0.586 |
| **A: Jev head, BCE** | **40 / 1e-3** | **40.1** | 69.2 | 54.6 | 27.7 | 0.485 | 0.588 |
| A: Jev head, ASL | 40 / 1e-3 | 38.7 | 68.4 | 51.9 | 26.7 | 0.482 | 0.581 |
| fixed linear head (decide state), BCE | 10 / 3e-4 | 50.2 | 64.2 | 53.8 | 45.6 | 0.472 | 0.559 |
| fixed linear head, ASL | 10 / 3e-4 | 55.5 | 67.7 | 57.9 | 51.8 | 0.480 | 0.575 |
| **fixed linear head, ASL** | **40 / 3e-4** | **61.0** | 72.0 | 62.1 | **58.0** | 0.493 | 0.593 |
(F1 @thr tuned on val itself.)

Reading:
- Head-only training works: zero-shot 21.1 → **40.1** (+19) for the open-vocab Jev head; 10 epochs was undertrained.
- **Loss:** BCE beats ASL for the Jev head (40.1 vs 38.7); ASL beats BCE for the linear head (55.5 vs 50.2 at 10 ep).
- **VideoJev init does not help** at 10 epochs (random init 34.9 vs 33.3) — the zero-shot head is not a better start.
- **The fixed linear head on the same frozen `<|decide|>` state is far stronger on seen classes: 61.0 vs 40.1**, and
  the gap is almost all tail (58.0 vs 27.7; head 72.0 vs 69.2). The frozen features carry the information; the
  bottleneck is the shared cosine scorer, which must place every class through one 512-d projection of its name state,
  while the linear head gets 2,560 free weights per class. Tail classes (few examples) suffer most.
- Implication for the headline (open-vocab scorer): seen-class accuracy costs ~21 mAP vs a fixed head unless the
  scorer gains per-class capacity for seen classes. Candidates (not run yet): TaskRes-style per-class residual on the
  class key (unseen classes use residual 0), hybrid Jev + linear score for seen classes, learnable temperature.
What is trained in step 15 (backbone, vision encoder and all 4B LM weights frozen; inputs = cached states):
- Jev head: `q` (2560→512) + `k` (2560→512) + 1 scalar bias = **2,622,465 params** (~0.06 % of the 4B model).
- Fixed linear head: 2560→140 = **358,540 params**.
- Data: 21,586 train clips (1 cached random name order each), 40 epochs, batch 64 → ~13.5k steps, **~1.5–2 min on the
  GPU**. Model selection on val (2,417 clips). No test-set numbers yet.
- Context: supervised AK SOTA (full training, e.g. MSQNet 73.1, ARTEMIS 79.8 — self-reported, test split) is still
  above 61.0; our numbers are on val and the heads see only frozen features.

## Step 16 — Giving the open-vocab head per-class capacity (2026-11-20 02:24–02:33)
New `train_head.py` heads (both start exactly at zero-shot: epoch-0 val mAP 21.12 in every run, checked):
- **(a) `jev_res`**: per-class residual r_c (140 × 512, zero init) added to each class key before L2-norm. Unseen
  classes keep r_c = 0 (pure name-based).
- **(b) `jev_lin`**: hybrid = Jev score + linear score on the `<|decide|>` state (zero init), linear part on seen
  classes only; unseen classes get the Jev score alone.
All 40 epochs, batch 64, best epoch by val mAP. Script `run_step16.sh`, log `runs/step16.log`.

| run | loss / lr | mAP | head | middle | tail | F1 top-1 | F1 @thr |
|---|---|---|---|---|---|---|---|
| A: Jev head (step 15 best) | BCE / 1e-3 | 40.1 | 69.2 | 54.6 | 27.7 | 0.485 | 0.588 |
| (a) Jev + per-class residual | BCE / 1e-3 | 41.2 | 69.1 | 55.9 | 29.1 | 0.488 | 0.593 |
| (a) | BCE / 3e-4 | 40.8 | 69.3 | 56.0 | 28.4 | 0.485 | 0.589 |
| (a) | ASL / 1e-3 | 40.7 | 69.3 | 53.8 | 29.0 | 0.490 | 0.586 |
| **(b) hybrid Jev + linear** | **BCE / 1e-3** | **63.5** | 73.9 | 64.0 | **60.8** | 0.483 | 0.597 |
| (b) | BCE / 3e-4 | 60.8 | 72.5 | 62.8 | 57.4 | 0.501 | **0.609** |
| (b) | ASL / 3e-4 | 60.5 | 73.8 | 64.3 | 55.9 | 0.502 | 0.606 |
| fixed linear head (step 15 best) | ASL / 3e-4 | 61.0 | 72.0 | 62.1 | 58.0 | 0.493 | 0.593 |
| fixed linear head | ASL / 1e-3 | 40.7 | 74.6 | 55.7 | 27.1 | 0.500 | 0.592 |

Reading:
- **(a) barely helps (+1.1).** A per-class correction inside the cosine scorer does not recover the tail; the limit is
  not only per-class parameters but the normalized, fixed-scale (±10) cosine form, which seems hard to fit for rare
  classes.
- **(b) hybrid is the best model so far: 63.5 mAP, above the fixed linear head (61.0)**, and best on head, middle and
  tail. So the name-based Jev score adds signal on top of a per-class classifier for seen classes.
- The linear head is lr-sensitive (ASL at 1e-3 collapses to 40.7 on tail) — keep 3e-4 for it.
- Open question for the headline: inside the hybrid, the linear part may do most of the work for seen classes, so
  the Jev part may learn less about names than pure A. Only the unseen-class runs (step 6 of PLAN) can show whether
  the hybrid's unseen classes (Jev score only) stay as good as pure A's.
Next needed: strict unseen-seed train caches (prompts with only the 105 seen names; val cache reused for the
generalized eval with all 140 names), ~19k clips × ~1 s ≈ 5 h per seed.

## Step 17 — Why does the open-vocab head lose to the linear head? (2026-11-20 02:47–03:15)
Hypotheses after step 16: (1) the shared 512-d query is too narrow, (2) L2-normalisation (cosine) throws away
strength, (3) the fixed ×10 scale limits the logit range. New `train_head.py` flags `--proj_dim`, `--no_norm`
(score = q·k/√dim + b), `--learn_scale`. All Jev head, BCE, 40 epochs, best of lr {1e-3, 3e-4}. `run_step17.sh`,
log `runs/step17.log`.

| variant | mAP | head | middle | tail |
|---|---|---|---|---|
| A, random init (control) | 40.6 | 69.8 | 55.7 | 28.0 |
| (3) learnable scale | 40.7 | 68.9 | 54.7 | 28.7 |
| (1) wide query/key 2560-d | 40.6 | 69.7 | 55.9 | 27.9 |
| (2) no normalisation | 44.2 | 71.1 | 57.0 | 33.1 |
| (1)+(2) wide, no norm | 45.0 | 71.6 | 57.9 | 33.8 |
| (1)+(2)+per-class residual | **49.1** | 71.5 | 59.6 | **39.9** |
| reference: fixed linear head / hybrid (b) | 61.0 / 63.5 | 72.0 / 73.9 | 62.1 / 64.0 | 58.0 / 60.8 |

Reading:
- **Hypothesis (1) is wrong:** a 5× wider query changes nothing (40.6). **(3) is wrong too** (40.7).
- **(2) is real but small:** dropping the cosine gives +3.6 (mostly tail, 28 → 33).
- Per-class capacity helps only once normalisation is gone: residual + no norm + wide = 49.1 (vs 41.2 for the residual
  with the cosine, step 16). Still 12 points below the linear head, although with the residual this head could in
  principle express a linear classifier (score includes q(d)·r_c, i.e. a per-class direction in the full 2560-d).
- Remaining gap: not explained yet. Candidates: the class side `k(option_end state)` changes from clip to clip and
  with the name position (step 12: order sensitivity; the primacy-bias figure there is withdrawn), adding noise a fixed per-class weight does not have; and the
  1/√dim scaling slows learning of the per-class path. Untested.
- Practical conclusion unchanged: the hybrid (b) — a plain linear part for seen classes plus the Jev score — is the
  best model (63.5); the modified Jev heads mainly matter for what they do on unseen classes.
Explainer page for steps 12–17 (model layers, prompt, caching code, the four heads, results, why): private artifact
https://claude.ai/artifact/GSES5ttyZkpWcHSuTJ8RDn (local copy `ak_eval/docs/head_lab.html`).

## Step 18 — Unseen-behaviour test, strict protocol (launched 2026-11-20 03:32, unattended overnight)
User asked (going to sleep): run (1) seed-0 unseen test, (2) Phase 0 literature check while the GPU caches,
(3) seeds 1–2 if seed 0 is promising; stop on critical problems, otherwise fix and continue; log everything.

**Protocol** (frozen before any result):
- Train cache per seed: `cache_feats.py train_u{s} 1 manifests/phase1/unseen_seed{s}_train.jsonl unseen_seed{s}.json`
  → prompts list only the 105 seen names (one random order per clip); clips whose labels are all unseen are dropped
  (step 12 decision); labels seen-only. Verified on a 30-clip smoke cache: 105 names in prompt, no held-out name,
  |Δlogit| 0.0000.
- Eval: existing `cache/val_o3` (all 140 names compete, 3 orders averaged) = generalized protocol.
  Report seen mAP, unseen mAP, harmonic mean H.
- `train_head.py --unseen_seed s`: per-class parts (residual r_c, hybrid linear part, linear head) are masked to 0
  for held-out classes; **epoch selection uses seen-class val mAP only** (held-out labels never used for selection).
  Regression: the all-class path still gives epoch-0 mAP 0.2112 (unchanged).
- Heads (40 epochs): u_A (Jev, BCE, lr 1e-3), u_nonorm_wide (dot product, 2560-d, random init, lr 3e-4),
  u_res_nonorm_wide (+ per-class residual, lr 3e-4), u_hyb (hybrid, BCE, lr 1e-3), u_linear (ASL, lr 3e-4; must
  sit at chance on unseen — sanity row).
- Reference per seed (val, from step-12/16 caches): zero-shot unseen-class mAP s0/s1/s2 = 16.3 / 15.9 / 18.9 (floor);
  hybrid trained WITH those classes = 59.8 / 58.1 / 61.4 (ceiling).
- **Continue rule for seeds 1–2 (set before seeing seed 0):** continue if the best open-vocab head (u_A, u_nonorm_wide,
  u_res_nonorm_wide or u_hyb) reaches unseen mAP ≥ floor + 3 (seed 0: ≥ 19.3). Otherwise stop after seed 0 and report.
Runner: `run_unseen.sh` (detached), log `runs/unseen.log`, per-seed summary `runs/unseen_seed{s}_summary.txt`.

## Step 19 — Phase 0 literature check (2026-11-20 03:33–03:40, while seed 0 caches) → `docs/phase0_literature.md`
- No prior work applying VideoJev / a candidate-scoring video LLM to animal behaviour found; no AK unseen-*behaviour*
  protocol found (AK's own "unseen" = unseen species). Novelty looks intact (search not exhaustive).
- **Metric warning (verified in code):** MSQNet's AK "mAP" 73.1 is computed with torchmetrics
  `MultilabelAveragePrecision(average='micro')` = micro-AP, not the official per-class mAP. Later numbers in that line
  (Mamba-MSQNet 78.9, ARTEMIS 79.8, ARTEMIS2 82.4) likely the same, unverified.
- Our val numbers in micro-AP: A 69.1, linear 69.0, hybrid 68.9, no-norm+wide+residual 70.3 (per-class mAP 40.1 /
  61.0 / 63.5 / 49.1); zero-shot 17.4. → The 2026-11-09 note ("SOTA 73–82 vs our numbers") compared different
  metrics; corrected here. `metrics.report` now also returns `microAP`.
- EthoCLIP (CVPR 2026) AK numbers could not be fetched (CVF 403) — needs manual PDF download.

### Step 18 results — seed 0 (cache 03:32–07:57, 16,986 clips, 1 corrupt skipped, |Δlogit| 0.0000; heads 07:57–08:05)
Val, generalized protocol (all 140 names compete), epoch chosen on **seen** mAP. Per-class mAP.

| head | all | seen (105) | unseen (35) | H | best ep |
|---|---|---|---|---|---|
| zero-shot (floor) | 21.1 | 23.1 | **16.3** | 19.2 | – |
| u_A (Jev, BCE) | 32.9 | 42.2 | 11.0 | 17.5 | 39 |
| u_nonorm_wide | 37.1 | 48.4 | 10.2 | 16.9 | 30 |
| u_res_nonorm_wide | 37.8 | 49.7 | 9.6 | 16.1 | 40 |
| **u_hyb** | **48.2** | **61.8** | 16.0 | **25.4** | 36 |
| u_linear (sanity: chance on unseen) | 42.2 | 59.2 | 2.1 | 4.0 | 40 |
| ceiling: hybrid trained with all classes (step 16) | – | – | 59.8 | – | – |

**Continue rule: FAIL** (best open-vocab unseen 16.0 < 19.3) → runner stopped after seed 0 as planned (`runs/UNSEEN_STOPPED`);
seeds 1–2 not run. No technical problems (cache verified, sanity row at chance as expected).

Seen / unseen mAP over epochs (from `metrics.json` curves):
- u_A: ep0 23/16.3 → ep1 27/19.1 → **ep2 27/19.5** → ep5 31/17.9 → ep10 31/15.0 → ep20 39/10.8 → ep40 42/12.0
- u_hyb: ep0 23/16.3 → **ep2 44/18.9** → ep5 51/18.6 → ep10 56/18.2 → ep20 59/17.5 → ep40 62/15.6
- u_nonorm_wide (random init): unstable, 3.0 → 15.8 → … → 9.5.

Reading:
- **Training on seen names destroys the open-vocab ability over time.** Unseen mAP rises for 1–2 epochs (A: 16.3 →
  19.5, above the rule threshold) and then falls well below zero-shot (12.0) while seen mAP keeps rising. The scorer
  overfits to the 105 names it sees; selection on seen mAP picks late epochs, the worst for unseen.
- The hybrid protects unseen much better (stays ~18 until epoch ~20, ends 15.6 ≈ zero-shot) because its linear part
  absorbs most of the seen-class fitting, so the Jev part moves less. It also has the best seen and H.
- Dot-product / wide / residual variants (step 17's best seen-class fixes) are worse on unseen and unstable from
  random init — capacity that helps seen classes hurts transfer.
- Implication: the open-vocab claim needs an anti-forgetting method plus a legitimate way to pick the stopping point
  without unseen labels (standard ZSL practice: hold out some seen classes as "pseudo-unseen" validation classes).
  Candidates, all cheap on the existing seed-0 cache: freeze the name projection k (train q + bias only), lower LR /
  short schedule, weight-space interpolation with the VideoJev init (WiSE-FT), L2 pull toward the init.

## Step 20 — Are the heads overfitting the videos? Train clips vs new clips (2026-11-20 ~08:50)
User concern after step 18: "we are overfitting the whole stuff". Check: same trained heads (all 140 classes,
steps 15–16) scored on 5,000 random TRAIN clips vs the 2,417 VAL clips (new videos, never trained on).
Saved: `runs/head/train_vs_val_gap.json`.

| head | train clips | new clips (val) | gap | micro-AP train / new |
|---|---|---|---|---|
| A: Jev head | 43.6 | 40.1 | 3.5 | 72.5 / 69.1 |
| fixed linear head | 83.2 | 61.0 | 22.2 | 74.3 / 69.0 |
| hybrid (b) | 86.7 | 63.5 | 23.2 | 74.7 / 68.9 |

Reading:
- On **new clips with the seen labels** the heads work (hybrid 63.5 per-class, ~69 micro). The step-18 failure is
  overfitting to the **label names** (open-vocab transfer), not to the videos.
- The Jev head barely overfits clips (gap 3.5) — it is capacity-limited, not memorising.
- Linear/hybrid memorise training clips in per-class mAP (gap ~22) but barely in micro-AP (~5): the memorisation is
  in rare classes with few clips. Room for regularisation (stronger weight decay, dropout, label smoothing) on the
  per-class part.
- Test split still untouched (kept for final runs).

## Step 21 — Planning: does the ACE playbook help the trained heads? (2026-11-20 ~09:10, facts only)
User question: does the arm-R ACE playbook help in both framings (closed-set and open-vocab)?
Facts gathered before designing the run:
- Playbook = `manifests/ace_R_playbooks.json`, one text per animal family (7), 23k–67k chars (~6k tokens; birds ~16k),
  prepended as "Guidelines learned for recognizing <family> actions: … Question: …" (as in steps 7/10).
- Provenance: ACE run `hier_seeded/…_action_online` (`run_config.json`: mode online, start_sample_idx 0, seeded from
  `ab_playbook_snapshot.txt`); held-out pool = official test[520:6096] → it was learned on the first official TEST
  clips. Our val (from official train) is not in that stream; the seed snapshot's provenance is unknown. For final
  test numbers, test[0:520] must be excluded if the playbook is used.
- It mentions 50 of the 140 AK names, including 12 of seed 0's 35 held-out names (Chasing, Chirping, Climbing,
  Defecating, Fighting, Fleeing, Grooming, Jumping, Moving, Sensing, Sinking, Surfacing) → it cannot be used as-is in
  the strict unseen protocol; and it was learned with labels of all classes (indirect supervision on unseen classes).
- Speed (8 clips, 8/4 fps): forward 0.08–0.95 s plain vs 0.63–2.12 s with playbook (birds ~2 s, prompt 18–25k tokens);
  peak 13 GB. ≈1.9 s/clip/order incl. video encoding → val 1 order ≈1.3 h, 3 orders ≈3.2 h; full train ≈11 h;
  a 6k-clip train subset ≈3.2 h.
- Prior zero-shot evidence: playbook raised F1 top-1 0.165→0.306 but not mAP (step 7: +1.2 ns; step 10: 30.0 vs 31.2).
**Design (user, 09:15):** no retraining. Take the heads already trained (steps 15–16 closed-set, step 18 seed-0
open-vocab) and add the playbook to the prompt **at test time only** — the ACE idea of adding context without
training. For open-vocab, the full playbook is used on purpose: it carries information about hidden behaviours
(12/35 seed-0 hidden names appear in it), which is exactly what test-time context is for. Caveat kept: the playbook
was learned by ACE with labels of all classes on official test clips.
- `cache_feats.py` gained `PLAYBOOK=<json>` (env): prompt = "Guidelines learned for recognizing <family> actions:
  <playbook> Question: …". Smoke test: same name order as `val_o3` order 0, |Δlogit| 0.0000, states change
  (per-clip logit corr 0.69–0.93 vs plain).
- `run_playbook.sh` (detached, 09:17): val 2,417 clips × order 0 with playbook → `cache/val_pb_o1` (~1.3 h).
- `eval_playbook.py`: scores every saved head on plain order 0 vs playbook order 0 (paired), mAP / tail / micro-AP /
  F1, seen/unseen/H for seed 0, bootstrap CI over clips.
- **Order-noise warning (dry run, plain order 0 vs plain order 1, no playbook):** the hybrid moves −4.1 mAP (CI
  [−5.7, −0.2]), A −1.0, linear −1.8, zero-shot +0.3. A single name order is noisy by several points, and the
  bootstrap over clips does not capture that. Playbook effects smaller than ~±4 need orders 1–2 with playbook too
  (+~2 h) before being trusted.

### Step 21 results — playbook added at test time to already-trained heads (2026-11-20 10:52)
Cache `val_pb_o1` done 09:17–10:51 (2.33 s/clip, |Δlogit| 0.0000). `eval_playbook.py` → `runs/head/playbook_eval.json`.
Val, name order 0 for both arms (paired), per-class mAP unless stated; Δ with bootstrap CI over clips.

| head (weights unchanged) | mAP plain → playbook | tail | micro-AP | F1 top-1 | Δ (CI) |
|---|---|---|---|---|---|
| zero-shot VideoJev head | 18.4 → 19.2 | 13.4 → 13.7 | 16.4 → **24.5** | 22.1 → **29.9** | +0.8 [−0.6, +2.3] ns |
| A: Jev head | 37.9 → 24.4 | 25.8 → 15.5 | 66.7 → 37.6 | 47.3 → 33.7 | −13.5 [−17.1, −12.2] SIG |
| fixed linear head | 56.8 → 40.6 | 52.1 → 34.1 | 67.4 → 30.4 | 48.7 → 27.0 | −16.3 [−19.3, −13.5] SIG |
| hybrid | 59.9 → 42.3 | 56.1 → 35.4 | 67.1 → 41.3 | 48.1 → 34.7 | −17.7 [−20.0, −14.0] SIG |

Open-vocab, seed 0 (unseen = 35 hidden classes):

| head | seen | unseen | H | Δ unseen (CI) |
|---|---|---|---|---|
| zero-shot | 19.5 → 20.4 | 16.0 → 16.5 | 17.5 → 18.2 | +0.6 [−2.0, +2.4] ns |
| u_A | 39.6 → 20.5 | 9.6 → 6.5 | 15.4 → 9.9 | −3.1 [−5.9, −1.7] SIG |
| u_hyb | 56.2 → 40.3 | 14.9 → 15.3 | 23.6 → 22.2 | +0.4 [−2.0, +2.8] ns |
| u_linear (sanity) | 53.6 → 38.8 | 2.1 → 2.1 | 4.0 → 4.0 | 0 |

Zero-shot head, classes the playbook names vs not (no significance test; small n):
seed-0 hidden & named (12) 26.3 → 29.4 (+3.0); hidden & not named (23) 10.6 → 9.8 (−0.7);
all named (47) 23.0 → 25.3 (+2.3); all not named (71) 15.4 → 15.2 (−0.2).

Reading:
- **Trained heads collapse with the playbook (−13 to −18 mAP, far beyond the ±4 order noise).** They learned on
  question-only states; the 6–16k-token playbook shifts every state the head reads, so their learned mapping no
  longer fits. Test-time context does not transfer to heads trained without it.
- **Untrained (zero-shot) head: same picture as steps 7/10** — per-clip ranking improves a lot (F1 top-1 +7.8,
  micro-AP +8.1: frequent behaviours rank higher across classes) but per-class mAP barely moves (+0.8 ns).
  A small gain appears on the classes the playbook actually names (+2–3), none on the rest.
- **Open-vocab: no gain on hidden behaviours** (zero-shot +0.6 ns, hybrid +0.4 ns, A −3.1), even though 12/35 hidden
  names are described in the playbook.
- Conclusion for both framings: as a test-time add-on to trained heads, the playbook does not help. Using it with a
  trained head would require training on playbook-conditioned states (~11 h train cache at 2.3 s/clip) — the only
  version not yet tested. Its clear value remains per-clip F1 for the zero-shot model.

## Step 22 — Closed-set framing chosen; finalize the hybrid recipe on val (started 2026-11-20 ~11:05)
User decision: go closed-set first (recorded in PLAN.md "Decision 2026-11-20"). Main model = hybrid head on frozen
VideoJev-4B states. Open-vocab parked.
Motivation for this sweep: step 20 showed the hybrid memorises rare-class training clips (train 86.7 vs val 63.5
per-class). New `train_head.py` flags: `--wd` (AdamW weight decay, default 0.01) and `--dropout` (on the decide state
before the per-class linear part, training only). Sweep `run_step22.sh` (11 runs, hybrid BCE lr 1e-3 unless noted):
3 seeds of the step-16 recipe (run-to-run noise), 20/80 epochs, wd 0.1/0.5, dropout 0.2/0.5, dropout 0.5 + wd 0.1,
dropout 0.5 at lr 3e-4. Log `runs/step22.log` (summary table at the end). Epoch selection on val mAP as before.

### Step 22 results (2026-11-20 11:05–11:45)
Hybrid head (BCE, lr 1e-3, wd 0.01) on the full train cache; val per-class mAP / micro-AP; best epoch by val mAP.

| run | mAP | head | middle | tail | micro-AP | F1 top-1 | F1 @thr | best ep |
|---|---|---|---|---|---|---|---|---|
| 40 ep, seed 0 / 1 / 2 | 63.5 / 63.4 / 63.2 | 73.9–75.1 | 64.0–65.3 | 59.7–60.8 | 68.9 / 73.5 / 73.6 | 0.48–0.51 | 0.60–0.62 | 25 / 39 / 40 |
| 20 ep | 61.9 | 72.8 | 63.2 | 58.8 | 71.3 | 0.500 | 0.607 | 20 |
| **80 ep, seed 0 / 1 / 2** | **64.2 / 64.0 / 64.8** | 76.7–76.9 | 66.8–66.9 | 60.0–61.2 | **74.9 / 74.8 / 75.6** | 0.51–0.52 | 0.63–0.64 | 79 / 68 / 77 |
| 160 ep | 65.4 | 77.6 | 67.5 | 61.8 | 72.6 | 0.501 | 0.619 | 100 |
| wd 0.1 / 0.5 | 62.9 / 60.5 | | | | 72.1 / 68.4 | | | |
| dropout 0.2 / 0.5 | 62.6 / 59.2 | | | | 70.9 / 69.7 | | | |
| dropout 0.5 + wd 0.1 | 59.8 | | | | 69.6 | | | |
| dropout 0.5, lr 3e-4 | 57.9 | | | | 70.8 | | | |

Reading:
- **Seed noise is small for per-class mAP** (40 ep: 63.2–63.5; 80 ep: 64.0–64.8) **but large for micro-AP** at
  40 epochs (68.9–73.6): micro depends on cross-class calibration, which keeps improving late; the per-class-mAP
  selection can stop early (seed 0 picked epoch 25).
- **Regularisation hurts** (weight decay and dropout all lower), despite the step-20 memorisation gap — the
  rare-class memorisation is not what limits val.
- **Longer training helps a little:** 80 epochs = 64.3 ± 0.4 per-class / 75.1 micro (3 seeds); 160 epochs 65.4
  (1 seed, best epoch 100, micro lower 72.6) — within ~1 point and with more val-selection bias.
- **Frozen recipe for closed-set:** hybrid (Jev cosine head from VideoJev init + per-class linear on the decide
  state), BCE, AdamW lr 1e-3, wd 0.01, no dropout, batch 64, 80 epochs, checkpoint = best val per-class mAP,
  3 seeds. Val: 64.3 ± 0.4 per-class mAP, 75.1 ± 0.4 micro-AP. Runs `runs/head/c_ep80{,_s1,_s2}`.

## Step 23 — Official test cache + generative baseline setup (started 2026-11-20 12:47)
User approved (after asking why caching is needed — it is the same frozen backbone + head, split in two so the
slow backbone pass runs once for all heads).
- `run_testcache.sh` (detached): official test, 6,096 clips × 3 random name orders (same protocol as val_o3), question
  only → `cache/test_o3` (~3.5 h, ~13 GB). Labels not used until the single final evaluation.
- Base model for the generative baseline: **Qwen/Qwen3.5-4B** (VideoJev-4B's base per its README), downloading to
  `models/Qwen3.5-4B` (log `runs/qwen_download.log`; unauthenticated HF download).
- `gen_baseline.py`: original Qwen3.5-4B, zero-shot, same frames as VideoJev (its `prepare_video`, 8/4 fps), prompt =
  question + the 140 raw names listed in name order 0 + "Answer with the name of the action from the list.",
  thinking off. One prefix forward, then the hybrid cache (full-attention KV + linear-attention conv/recurrent states)
  is branched 35× per chunk and every name is scored as the answer: mean and sum of token log-probs (both saved).
  Check: branched-cache scores = plain full forward with the name appended (Δ ≤ 0.007 on 3 classes, bf16).
  Smoke (5 val clips): sensible top-3 (e.g. GT Chirping → Calling, Chirping, …); mean-normalised scores favour long
  names ("Performing allo-grooming") → mean vs sum to be chosen on val.
  Timing (5 clips, sharing the GPU with caching): prefix 0.5–2.9 s + scoring 0.4–1.0 s per clip (first clip 8 s warm-up).
- `run_gen.sh` (detached, 12:51): val[0:600] (normalisation choice + speed), then full test after `TESTCACHE_DONE`.
- Incident (12:53): `gen_baseline.py` hit CUDA OOM on the 9th val clip — branching a long prefix 35× (KV copies)
  next to the running test-cache job (14 GB). The retry loop then marked val "done" with 8 clips. Fix: branch size
  adapts to prefix length (~140k cached token-copies per batch) and halves on OOM down to 1; a clip is skipped (and
  logged `SKIP OOM`) only if even 1 copy fails. `run_gen.sh` now checks the row count before moving on. Relaunched
  12:54 (resumed); passed the failing clip. The test-cache job was not affected.

### Step 23 — generative baseline on val[0:600] (finished 13:20; no clips skipped)
Same 600 clips for every row; 86 active classes, so absolute numbers are higher than on the full val (compare rows,
not with other tables). Saved `runs/gen_val/val600_eval.json`.

| model | mAP | head | middle | tail | micro-AP | F1 top-1 | F1 top-2 |
|---|---|---|---|---|---|---|---|
| generative Qwen3.5-4B, mean log-prob | 22.1 | 38.0 | 16.5 | 19.2 | 6.9 | 0.167 | 0.181 |
| generative Qwen3.5-4B, sum log-prob | 22.1 | 38.0 | 16.5 | 19.2 | 12.3 | 0.184 | 0.219 |
| VideoJev zero-shot, name order 0 | 25.0 | 41.0 | 18.2 | 22.9 | 16.7 | 0.227 | 0.251 |
| VideoJev zero-shot, 3 orders | 29.5 | 42.1 | 19.9 | 30.5 | 18.0 | 0.244 | 0.268 |
| fixed linear head | 69.9 | 72.8 | 68.4 | 69.8 | 70.6 | 0.501 | 0.525 |
| hybrid (c_ep80) | 74.0 | 77.0 | 74.1 | 72.7 | 76.2 | 0.514 | 0.552 |

Reading:
- **Mean vs sum gives identical per-class mAP** (expected: for a fixed class the length normalisation is a constant,
  so the ranking of clips is unchanged); sum is better for micro-AP and F1 → **use sum** for the test run.
- Zero-shot, same input and name order: **scoring (VideoJev) beats generating (its base Qwen3.5-4B)**: 25.0 vs 22.1
  per-class, 16.7 vs 12.3 micro, F1 top-1 0.227 vs 0.184. Averaging 3 name orders adds more for VideoJev (29.5).
- Speed (GPU shared with the caching job, so indicative only): generative 2.43 s/clip (prefix 1.45 + scoring 140
  names 0.97). A clean, unshared speed measurement for both models is still needed.

## Step 24 — FINAL official test evaluation, VideoJev heads (2026-11-20 16:23–16:50) → `runs/final_test.json`
Test cache finished 16:22: 6,096/6,096 clips × 3 name orders, 0 unreadable, head(cache) vs live logits on 200 clips
max |Δ| 0.0000, top-1 agreement 1.0. Zero-shot from the cached logits: 21.6 per-class mAP (127 active classes).
`final_test.py`: heads loaded as trained (no change after test labels were opened); scores = mean over the 3 name
orders (val protocol); each head's F1 threshold tuned on val, applied unchanged on test. Val sanity: recomputed val
mAP equals the stored best_val for all 5 trained heads (exact). This is the one planned test look.

| model (TEST, 6,096 clips, 127 active classes) | mAP | head | middle | tail | micro-AP | F1 top-1 | F1 top-2 | F1 @val-thr |
|---|---|---|---|---|---|---|---|---|
| zero-shot VideoJev head | 21.6 | 43.4 | 13.5 | 20.0 | 18.0 | 23.2 | 26.7 | 26.3 |
| A: VideoJev-style head trained (A_bce_e40_lr1e-3) | 35.1 | 64.0 | 44.2 | 25.8 | 66.2 | 48.0 | 50.7 | 57.0 |
| fixed linear head (linear_asl_e40) | 47.8 | 64.9 | 53.5 | 42.2 | 65.5 | 47.7 | 49.8 | 56.8 |
| **hybrid recipe, 3 seeds (mean ± std)** | **51.5 ± 0.2** | 69.5 ± 0.1 | 58.3 ± 0.0 | 45.3 ± 0.4 | **70.9 ± 0.3** | 49.8 ± 0.2 | 53.2 ± 0.4 | 60.5 ± 0.1 |
| hybrid seed ensemble (extra row) | 51.7 | 69.6 | 58.3 | 45.6 | 71.6 | 50.3 | 53.8 | 61.1 |

Paired clip bootstrap (1,000): hybrid s0 − linear = **+3.6 [+2.1, +5.0]** (significant); hybrid s0 − zero-shot =
+29.8 [+27.9, +34.4]. Test mAP 95% CI: hybrid s0 [50.7, 56.5], linear [47.3, 53.0].
(The generative row in this run is a placeholder from only 49 clips — ignore; the real one comes after GEN_TEST_DONE.)

Reading:
- **Ranking from val holds on test**: hybrid > linear > A > zero-shot, and hybrid beats linear significantly
  (+3.6 per-class, +5.4 micro-AP). Seeds are very stable (std 0.2).
- **Literature context** (metric stated): per-class mAP 51.5 vs AK paper I3D 16.5 / SlowFast 20.5 / X3D 25.3;
  micro-AP 70.9 vs MSQNet 73.1 (MSQNet fine-tunes its video backbone; ours is a frozen backbone + ~3.0M-param head [corrected 2026-11-24, was "0.7M"]).
  ARTEMIS-line numbers (78–82) have unverified metric.
- **Val overestimated the trained heads**: val → test per-class mAP hybrid 64.3 → 51.5, linear 61.0 → 47.8,
  A 40.1 → 35.1; micro-AP 75.1 → 70.9. **Zero-shot did not drop** (21.1 → 21.6), so the test clips are not harder
  per se; the drop is specific to what the heads learned from train.
  Diagnostics (hybrid ensemble, 113 classes active in both): the drop is present in every frequency bin
  (val-positives 1–3: 54.1 → 41.7; 50+: 76.1 → 67.7; train-positives 500+: 77.2 → 71.0) — not only rare-class noise.
  Hypothesis: val was carved at random from AK train clips, which likely share source videos / scenes with the
  training clips, while the official test split is separate → val rewards memorising scenes (fits step 20: train vs
  new-clip gap ~22 per-class). A nearest-neighbour check on standardised <|decide|> states found **no** difference
  (median nearest-train cosine: train 0.750, val 0.743, test 0.742), so the hypothesis is NOT confirmed; the decide
  state may be too coarse to show scene overlap. AK has no source-video ids in our manifests.
  Consequence: val numbers in steps 15–22 are optimistic in absolute terms; relative decisions (hybrid > linear,
  BCE, no regularisation, 80 epochs) were confirmed on test for the main comparison only.

## Step 25 — FINAL test: generative baseline + clean speed (gen test 16:22–18:48; eval 18:50–19:10)
`gen_baseline.py test`: all 6,096 clips, 0 skipped (adaptive chunking held), GPU not shared after 16:22.
F1 threshold of the generative scores tuned on gen val[0:600]; VideoJev order-0 threshold tuned on val_o3 order 0.
Both rows use ONE name order (order 0, identical lists), so this is the like-for-like scoring vs generating test.
Saved in `runs/final_test.json` → `generative`.

| zero-shot, TEST 6,096 clips, name order 0 | mAP | head | middle | tail | micro-AP | F1 top-1 | F1 top-2 | F1 @val-thr |
|---|---|---|---|---|---|---|---|---|
| generative Qwen3.5-4B, sum log-prob | 15.0 | 38.7 | 10.2 | 11.7 | 12.0 | 17.7 | 22.0 | 22.7 |
| generative Qwen3.5-4B, mean log-prob | 15.0 | 38.7 | 10.2 | 11.7 | 7.0 | 16.4 | 17.5 | 6.2 |
| **VideoJev-4B zero-shot (scorer)** | **19.9** | 42.2 | 12.3 | 17.9 | **17.0** | 22.4 | 25.4 | 25.1 |
| (VideoJev zero-shot, 3 orders averaged, step 24) | 21.6 | 43.4 | 13.5 | 20.0 | 18.0 | 23.2 | 26.7 | 26.3 |

Paired clip bootstrap (VideoJev order 0 − generative sum): per-class mAP **+4.9 [+3.4, +6.2]**, micro-AP
**+5.0 [+4.6, +5.4]** (300 resamples) → significant. Scoring beats generating at zero-shot, same frames/prompt/order.

Speed (`speed_vj.py`, GPU idle, first 200 test clips minus 5 warm-up; timing from prepared pixels to 140 scores,
i.e. vision encoder + LM, same window as gen_baseline.py):
| model | mean s/clip | median s/clip |
|---|---|---|
| VideoJev-4B (one forward scores all 140 names) | **0.70** | 0.57 |
| generative Qwen3.5-4B (prefix forward + branched scoring of 140 names) | 1.28 | 1.09 |
→ VideoJev is **1.8× faster** on the same clips (whole test set, gen: mean 1.17 s, median prefix 4,225 tokens).
Note: the generative number already uses an optimised scorer (one shared prefix, KV/state branching); a naive
140-forwards implementation would be far slower. Free-form generation (no scoring) was not timed.

Reading:
- The test confirms the val[0:600] result (step 23): the scorer head is both more accurate and faster than
  log-likelihood scoring with its own base LLM. Gap is largest on tail classes (17.9 vs 11.7).
- Complete final test picture (per-class / micro): generative 15.0/12.0 → VideoJev zero-shot 19.9/17.0 (21.6/18.0
  with 3 orders) → A 35.1/66.2 → linear 47.8/65.5 → **hybrid 51.5±0.2 / 70.9±0.3**.

## Step 26 — What the final test results tell us (interpretation, 2026-11-20 ~19:30; discussed with the user)
Test data for every row of steps 24–25: official AK action-recognition test split, 6,096 clips, 140 labels
(multi-label), 127 classes with ≥1 test positive → per-class mAP averaged over 127 (official AK metric); head/mid/tail
= AK's official segments. Training data: 21,587 clips (21,586 readable), val 2,417 (carved from official train; train
+ val = 24,004 = AK official train). Test labels opened once. Frames 8 fps (<10 s) / 4 fps. Rows with one name order:
generative and "VideoJev zero-shot order 0"; all other rows average 3 name orders. (The pre-Phase-1 zero-shot 19.8 was
on a 2,802-clip test subset — not comparable.)

Supported:
1. Frozen VideoJev + ~3.0M-param head [corrected 2026-11-24, was "~0.7M"] is a strong, cheap recogniser: per-class 21.6 → **51.5 ± 0.2** (≈2× AK-paper
   end-to-end baselines, X3D 25.3); micro-AP **70.9** vs MSQNet 73.1 (which fine-tunes its video backbone).
2. Scoring beats generating zero-shot (+4.9 per-class, +5.0 micro, significant; 1.8× faster), largest gap on tail.
Not supported / limits:
3. Most of the trained gain comes from the frozen features, not from name scoring: A (pure Jev head) 35.1 <
   linear 47.8 < hybrid 51.5; the name-scoring path adds a significant but modest +3.6 over linear.
4. Open-vocab headline failed (step 18: unseen 16.0 < zero-shot floor 16.3) → no open-vocabulary claim for now.
5. Generalisation to new clips is the weak spot: tail 45 vs head 69; val overestimated trained heads by ~13
   per-class (zero-shot unchanged) → partial memorisation; cause unknown.
6. Playbook did not help trained heads; SOTA comparison partial (ARTEMIS line 78–82, metric unverified); one
   dataset, one backbone.
Defensible story now: "a frozen candidate-scoring video LLM is a cheap, strong animal-behaviour recogniser, and
scoring beats generating" (workshop level; not SOTA, not open-vocab).
Next, in order (user chose to start with 1): (1) explain the val→test gap; (2) MammalNet zero-shot (second dataset
for scoring vs generating); (3) LoRA version B (does backbone adaptation close the gap to 73–82 micro, help tail?);
(4) open-vocab anti-forgetting fixes only if that headline is wanted back.

## Step 27 — Why val overestimates the trained heads (2026-11-20 ~19:45) → `gap_diag.py`, `runs/gap_diag.json`
Question: val → test per-class mAP drops ~13 for every trained head (hybrid 64.3 → 51.5), not for zero-shot
(21.1 → 21.6). AK ships no source-video ids; per-clip species are in `AR_metadata.xlsx` (saved as
`manifests/ak_ar_metadata.json`: 30,100 clips = 24,004 train + 6,096 test).

| check | val | test | reading |
|---|---|---|---|
| clips whose species all occur in train | 99.5% | 99.4% | species are not the cause |
| hybrid mAP on species-seen clips | 64.2 | 52.3 | drop is the same on species-seen clips |
| k-NN label transfer from train (k=10, standardised decide states), per-class / micro | 54.0 / 72.1 | 40.9 / 64.3 | **a method with no training shows the same ~13-point gap** |
| domain probe AUC (logistic reg., train vs X, held-out, 3 seeds) | 0.49 / 0.50 / 0.51 | 0.62 / 0.65 / 0.64 | **val is indistinguishable from train; test is a shifted distribution** |
| median nearest-train cosine (step 24) | 0.743 | 0.742 | test clips are not farther from train on average |
| labels per clip | 2.15 | 2.12 | label density same (train 2.17) |
Hybrid top-1 F1 by number of train clips of the same species: flat on test (0.47–0.53), so not a few-shot-species effect.

Reading:
- **Cause (supported):** the official test split is drawn from a different distribution than the train split
  (detectable from the features alone, AUC ≈ 0.63), while our val, carved at random from train, is i.i.d. with train
  (AUC 0.50). Anything that learns from train labels (k-NN, linear, hybrid, A) loses ~10–13 per-class points on test;
  zero-shot uses no train labels and loses nothing. The k-NN result shows this is a property of the data split, not of
  our heads overfitting more than a simple baseline would.
- Ruled out: species novelty, label density, test clips simply being "farther" from train.
- Not identified: what the shift is (AK has no source-video ids; likely different source videos / filming
  conditions per split, plus a shift in how features map to labels — neighbours are as close but less label-consistent).
- Consequences: (1) val is fine for **ranking** methods (all val decisions kept their order on test) but not for
  **absolute** numbers; (2) report test only; (3) the shift is a real-world generalisation problem → backbone adaptation
  (LoRA B) may or may not help; it must be judged on test-like data.
- Proposed fix for future model selection: a test-like val via adversarial validation (pick the ~10% train clips the
  domain probe scores as most test-like; uses unlabelled test inputs only), then check that its numbers track test.

## Step 28 — Test-like val by adversarial validation (2026-11-20 ~20:00–20:30) → `make_testlike_split.py`, `run_step28.sh`, `eval_tv.py`, `runs/tv_eval.json`
Goal (step 27 follow-up): a val whose numbers track test, for honest model selection (LoRA B next).
- Pool = all cached official-train clips: train_o1 (21,586) + old val order 0 (2,417) = 24,003.
- Probe: logistic regression pool-vs-test on standardised <|decide|> states (order 0), 5-fold cross-fitted (each pool
  clip scored by a probe that never saw it). Cross-fitted AUC 0.660. Uses unlabelled test inputs only, no test labels.
- `tv_testlike`: the 2,400 most test-like pool clips = val (100 active classes, 2.33 labels/clip); `tv_random`:
  2,400 random pool clips = control (113 active classes, 2.17 labels/clip). Train = the other 21,603 clips; no class
  lost from train in either split. Manifests: `manifests/phase1/tv_{testlike,random}.json`, `tv_summary.json`.
- `train_head.py` gained `--tv_split` (pool loaded from both caches, order 0, split by clip id; backup of the
  previous script: `runs/head/train_head.before_step28.py`). Retrained the frozen recipes unchanged: linear
  (ASL, lr 3e-4, 40 ep) and hybrid (jev_lin, BCE, lr 1e-3, wd 0.01, 80 ep); best epoch chosen on each split's val.
- All numbers with ONE name order (order 0) on val and test, so they differ from steps 24–25 (3 orders).

| head (split it was trained/selected on) | val mAP | test mAP | gap | val micro | test micro | gap |
|---|---|---|---|---|---|---|
| linear (test-like val) | 50.6 | 41.4 | +9.2 | 66.2 | 62.7 | +3.5 |
| hybrid (test-like val) | 54.0 | 45.2 | +8.8 | 69.8 | 66.2 | +3.6 |
| linear (random val, control) | 55.6 | 44.5 | +11.1 | 69.8 | 65.6 | +4.2 |
| hybrid (random val, control) | 58.4 | 47.1 | +11.3 | 69.3 | 65.2 | +4.1 |
| linear_asl_e40 (old val) | 56.8 | 45.0 | +11.8 | 67.4 | 63.8 | +3.6 |
| c_ep80 hybrid (old val) | 58.6 | 47.6 | +11.0 | 72.4 | 68.4 | +4.0 |

Reading:
- **The test-like val only partly works**: per-class gap 11 → 9 (micro gap unchanged, ~3.5–4). The feature-level
  shift the probe finds (AUC 0.66) explains only a small part of the val→test drop; most of the drop is a shift the
  decide states do not reveal (consistent with step 27: test neighbours are as close but less label-consistent).
- **It costs accuracy**: moving the 2,400 most test-like clips out of training lowers test mAP (hybrid 45.2 vs 47.1
  with a random val; linear 41.4 vs 44.5) — the most test-like training clips are the most useful ones.
- **The gap is remarkably constant across heads and splits** (+11.0 to +11.8 per-class for every random/old val;
  +3.6 to +4.2 micro), and the ranking hybrid > linear holds on every split (test +2.6 to +3.8).
- Decision: **do not adopt the test-like val.** Keep the original val for model selection/ranking, quote test only,
  and treat val as optimistic by a roughly constant ~11 per-class points (1 order; ~13 with 3 orders).
- Risk for LoRA B: backbone adaptation may change the gap itself (not just the level), which no val built from AK
  train can show. Mitigation options: (a) accept one extra test look per final LoRA config, reported as such;
  (b) report LoRA's val gain and test gain side by side and say whether the offset stayed ~constant.

## Step 29 — MammalNet zero-shot: data acquisition (started 2026-11-21 11:58)
- Source: github.com/Vision-CAIR/MammalNet README S3 links. `annotation.tar` (1.5 MB, 200 OK) downloaded to
  `data/mammalnet_ann/`. `trimmed_videos.tar.gz` → **HTTP 403** (not available). `full_video.tar.gz` → 200 OK,
  **391.9 GB** (391,903,167,363 bytes) — larger than free disk (111 GB). Project page: annotations CC BY; videos are
  YouTube-sourced.
- 12 behaviours (`behavior_to_id.txt`): drinks_water, sleeps, eats_food, mates_with_other_animals,
  nurses_or_breastfeeds_its_baby, pees, grooms/cleans_itself_or_other_animal, poops, fights_against_other_animals,
  hunts_other_animals, vomits, gives_birth_to_a_baby.
- Test split (`composition/test.csv`, columns: trimmed clip, behaviour id, genus id): **3,841 clips** from 3,542
  source videos; 549 clips are `<ytid>_<k>` (k-th annotated segment of a multi-segment video), the rest `<ytid>`.
  Segments come from `detection_annotations.json` (median 40 s; 67.6 h total; source videos 90.2 h).
  Behaviour counts in test: 285 / 446 / 826 / 435 / 313 / 127 / 148 / 118 / 609 / 271 / 22 / 241 (ids 0–11).
- Plan: stream the 392 GB tar from S3 in 1 GB range chunks (retries) into `tar -x -T test_members.txt`, keeping only
  the 3,542 test source videos (~65 GB est.) → `data/mammalnet/full_videos` (`fetch_test_videos.sh`, detached; log
  `data/mammalnet/fetch.log`). Measured ~18.5 MB/s → ~6 h. Then cut the 3,841 test segments, run VideoJev zero-shot
  (12 names, 3 orders) and the generative Qwen3.5-4B baseline, report top-1 accuracy + mAP.
- Open check before eval: mapping `<ytid>_<k>` → k-th annotation in the JSON list (verify against test.csv labels).
- 12:20 — User: "download only about 70gb data, we dont need that much". `stop_at_70.sh` (detached) stops the stream
  after 70 GB of the 392 GB archive (~18%, ETA ~13:05). Archive order looks arbitrary → the kept test videos are an
  effectively random ~18% subset (~620 source videos, ~680 test clips est.). The last file being written when the
  stream stops may be truncated → every kept video is checked for decodability before use. Extending later would
  require re-streaming from byte 0 (a gzip stream cannot resume mid-way).
- 12:20 — Prepared the MammalNet pipeline (`run_mn.sh`, detached; log `runs/mn.log`, markers `runs/MN_DONE/FAILED`):
  waits for the 70 GB stop → `mn_cut.py` → `mn_zs.py` (VideoJev) → `mn_gen.py` (generative).
  - Clip ↔ segment mapping verified on the annotations: `<ytid>` = its single annotation (3,292/3,292 have exactly 1);
    `<ytid>_<k>` = annotations[k-1] (label matches test.csv for 549/549; annotations[k] would match only 299).
  - `mn_cut.py`: PyAV re-encode (libx264 crf 18, source fps) of frames in [start, end]. First version wrote frames
    without timestamps (clip duration 0 s, mux error) → fixed (pts = frame index, time base = 1/fps); smoke on 6
    clips: durations equal segment lengths (1.9–112 s), frame counts match.
  - `mn_zs.py`: VideoJev zero-shot, AK protocol unchanged (fps rule, question, '.'-suffixed raw names, 3 name orders).
  - `mn_gen.py`: copy of `gen_baseline.py` with the 12 names (sum/mean log-prob, order 0, same prompt template).
  - No ffmpeg binary on the machine; PyAV's bundled codecs are used.
- Smoke test on 6 clips (~12:20–12:24): VideoJev 5/6 correct, generative 5/6 (both miss "gives birth"; VJ says
  vomits, gen drinks water). Incident: `mn_gen.py` OOM on an 85k-token clip (109 s) — the prefix forward returned
  logits for every position (85k × 248k vocab ≈ 40 GB). Fix: `logits_to_keep=1` (only the last position is used;
  identical result). AK prefixes were ~4k tokens, so `gen_baseline.py` was unaffected.
- Cost: MammalNet clips are long (median segment 40 s → up to 85k visual tokens); VideoJev with 3 name orders took
  45 s on the longest clip. Decision: **VideoJev with 1 name order (order 0)** = exactly the generative baseline's
  order → like-for-like comparison, ~3× cheaper (`MN_ORDERS=1` in `run_mn.sh`). 3-order averaging is not run here.
- Progress check 2026-11-21 17:50:
  - Stream stopped at 70 GB (13:01:55): 641 test source videos kept (13 GB) → **695 test clips** cut (0 bad sources,
    0 too-short; 3,146 clips skipped = source not downloaded). Class counts follow the random subset.
  - Cutting took **80 min** (13:02–14:22), not ~20: PyAV re-encodes every frame of long segments (median 36 s,
    max 535 s); clips use 17 GB.
  - Incident: VideoJev is running with **3 name orders, not 1** — the `MN_ORDERS=1` edit was made with sed while
    `run_mn.sh` was already running; bash had already read that part of the script. Not harmful: order 0 gives the
    like-for-like comparison and the 3-order average comes for free; only slower. Speed on MammalNet therefore not
    comparable (VideoJev timing includes 3 forwards) → the clean speed result stays the AK one (step 25).
  - VideoJev: 487/695 at 17:50 (mean 21 s/clip, median 7 s; tokens median 19k, max 209k). ETA ~19:00; generative
    afterwards, ETA ~20:30–21:00. `mn_eval.py` now also reports the 3-order average.
- Check 2026-11-21 23:20:
  - **VideoJev finished, all 695 clips** (14:22–~20:15; mean 25.3 s/clip, median 8.8 s, 3 forwards each).
    Zero-shot, no training on MammalNet:

    | VideoJev-4B zero-shot | top-1 | mean class acc | 12-class mAP |
    |---|---|---|---|
    | name order 0 | 67.8 | 60.2 | 68.9 |
    | 3-order average | 68.2 | 60.8 | 69.6 |
    | majority class (eats food) | 23.2 | 8.3 | — |

    - Per class top-1 (order 0): eats food 86, grooms 88, drinks water 85, nurses 82, sleeps 81, fights 55,
      poops 53, gives birth 51, pees 44, mates 43, hunts 38, vomits 17 (n=6).
    - By clip length (visual tokens): <20k 64.1 (n=326), 20–85k 73.2 (n=261), >85k 65.7 (n=108) → very long
      clips are not a failure mode for VideoJev.
    - The partial result at 17:50 (69.2 on 487 clips) was close; the final number is 67.8.
  - **Incident: the generative run crashed** (20:15–20:47). `mn_gen.py` stopped at 149/695: the **prefix forward
    itself** runs out of memory (48 GB) on clip `l5R4f7Ahwrg` (191,880 tokens). Only the branch step had an OOM
    fallback. `run_mn.sh` retried 3× on the same clip, then wrote MN_DONE with 149 rows. Nothing ran 20:47–23:20.
  - Fix (backup `runs/mn_gen.before_oomfix.py`): prefix OOM → clip skipped and recorded in
    `runs/mn_gen/skipped_oom.jsonl`; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Resumed 23:21 with
    `run_mn_gen2.sh` (markers `runs/MN_GEN_DONE` / `MN_GEN_FAILED`). Largest clip the generative model handled so far
    = 176k tokens; 63 clips are >120k tokens, so some will be skipped.
  - Consequence for the comparison: the head-to-head uses the clips both models scored (intersection). VideoJev is
    also reported on the skipped clips, which only VideoJev could process on this GPU, a practical memory advantage on
    this GPU (VideoJev ran up to 209k tokens; cause of the difference not investigated).
- **Generative run finished 2026-11-22 01:19.** 666 clips scored, 29 skipped (prefix does not fit in 48 GB; all
  ≥168k tokens, listed in `runs/mn_gen/skipped_oom.jsonl`). 666 + 29 = 695 → nothing lost silently.

### Step 29 result — MammalNet zero-shot, 12 behaviours, single-label (`mn_eval.py` → `runs/mn_eval.json`)

Common clips = 666 (both models scored). Neither model was trained on MammalNet. Comparator fixed in advance =
generative **sum** log-prob, name order 0 (the same choice as on AK).

| model (zero-shot) | top-1 | mean class acc | 12-class mAP |
|---|---|---|---|
| VideoJev-4B, name order 0 | 67.9 | 60.1 | 69.0 |
| VideoJev-4B, 3-order average | 68.3 | 60.6 | 69.7 |
| **generative Qwen3.5-4B, sum log-prob** | **70.6** | **63.3** | **71.1** |
| generative Qwen3.5-4B, mean log-prob | 66.1 | 58.1 | 71.1 |
| majority class | 23.2 | 8.3 | — |

- **VideoJev − generative (paired bootstrap, 1,000):** top-1 **−2.7 [−5.3, +0.0]**, mean class acc −3.2 [−8.5, +1.0],
  mAP −2.1 [−6.0, +1.7]. → On MammalNet the generative baseline is **slightly better or equal**; VideoJev's AK
  advantage (+4.9 per-class mAP, CI excludes 0) **does not transfer**. Top-1 difference is borderline (CI touches 0);
  mAP difference is not significant.
- VideoJev on all 695 clips: 67.8 top-1; on the 29 clips only VideoJev could process: 65.5 (n small).
- By clip length (VideoJev / generative top-1): <20k tokens 64.1 / 67.5 (n=326); 20–85k 73.2 / 74.3 (n=261);
  >85k 65.8 / 70.9 (n=79). Generative is ahead in every bin; no length effect explains the gap.
- Per class (VideoJev o0 / generative): generative much better on **hunts** 38/64, **pees** 44/61, vomits 17/33 (n=6),
  mates 41/48; VideoJev better on **poops** 53/21, sleeps 81/74, gives birth 49/44; the rest within ±5.
- Prediction bias: VideoJev over-predicts **grooms** (101 predictions vs 26 true clips); generative over-predicts
  eats food (171 vs 153) and nurses (90 vs 54); both under-predict fights (≈66 vs 115).

**Interpretation**
- The AK win of the scorer over the generative baseline is dataset-dependent. Differences between the setups: AK =
  140 fine-grained, multi-label names, short clips (~4k tokens); MammalNet = 12 coarse, everyday phrases
  ("eats food", "hunts other animals"), one label, long clips. Plain everyday phrases are exactly what a generative LM
  scores well by log-likelihood; on AK many names are rare words, where log-likelihood is dominated by token rarity.
  This is a hypothesis, not tested here.
- What does hold on both datasets: VideoJev zero-shot is far above chance / majority and is in the same range as the
  generative baseline without any task data.
- Mean vs sum log-prob gives the same mAP (71.1) but very different top-1 (66.1 vs 70.6): the length normalisation
  shifts which class wins the argmax, not the per-class ranking.
- **Speed, like-for-like** (2026-11-22 02:09–02:14; `run_mn_speed.sh` → `runs/mn_speed_vj/`, `runs/mn_speed.json`):
  VideoJev with **1 name order** on 60 random common clips (GPU otherwise idle). Logits identical to the main run
  (720/720 values) → same model, same scores.
  - VideoJev 6.56 s/clip mean (median 2.87) vs generative 7.03 (median 3.16) → **1.07× faster** (median per-clip
    ratio 1.08). On AK it was 1.8×. Reason: MammalNet clips are long, so the shared cost (encoding the video and the
    forward over the long video prefix) dominates; the generative model's extra cost (scoring 12 short names from the
    cached prefix) is small by comparison.
  - Caveat: generative times come from the main run (same GPU, also run alone), not re-measured side by side.

### Step 29 — what MammalNet changes (takeaway, 2026-11-22)
1. **The claim gets narrower.** Step 26's "scoring beats generating" holds on AK (+4.9 per-class mAP, 1.8× faster)
   but not on MammalNet (zero-shot ≈ tie, generative slightly ahead; speed ≈ equal on long clips). Defensible form:
   "VideoJev zero-shot is at least as good as its own generative backbone, and clearly better on AK's fine-grained
   140-name, multi-label task". Do not claim scoring > generating in general.
2. **Zero-shot transfer is real.** With no animal training, 67.8 top-1 on a second dataset (majority class 23.2), and
   VideoJev can process 200k-token clips that the generative path cannot fit on 48 GB.
3. **The main value is cheap adaptation, not zero-shot.** The zero-shot margin over the backbone is small and
   dataset-dependent; the large gain is the trained head (AK 21.6 → 51.5 per-class mAP vs generative 15.0). The
   headline should lead with adaptation; scoring vs generating is a supporting, qualified result.
4. **Speed claim needs a condition:** 1.8× on short clips with many candidates; ≈1.07× when video encoding /
   prefix dominates (long clips).
- Possible follow-ups (not run, user chose to document only): head trained on MammalNet (needs train videos = extra
  download + cutting), error analysis of VideoJev's "grooms" over-prediction (101 predictions vs 26 true).
- Updated story: "a frozen candidate-scoring video LLM is a cheap, strong animal-behaviour recogniser; zero-shot it
  matches or beats its generative backbone (clearly on AK, tie on MammalNet)".

## Step 30 — LoRA B (started 2026-11-22)
User decisions (2026-11-22): budget **~2 days GPU, one config first**; LoRA-tuned generative baseline **skipped**;
install `peft` in the `videojev` env OK. Plan: LoRA (rank 16, attention + MLP of the language model) + hybrid head
initialised from the trained seed-0 head (`c_ep80`), vision encoder frozen, BCE, fresh random name order per clip per
epoch; smoke test first (speed, memory, step-0 equivalence with the cached head); model selection on the old val;
one extra test look, reported as such, with val gain vs test gain side by side.
- 02:25 `peft` 0.22.0 installed in `videojev` (no other package changed). Script `train_lora.py`:
  LoRA via `peft.inject_adapter_in_model` on the language model only, targets q/k/v/o_proj (full attention),
  in_proj_qkv / in_proj_z / out_proj (linear attention), gate/up/down_proj (MLP); rank 16, alpha 32, dropout 0.05
  → **29.9M trainable LoRA params** + hybrid head (from `c_ep80`). Gradient checkpointing (non-reentrant). Vision
  encoder frozen and run live (no grad). One clip per forward, gradient accumulation 16 clips. LoRA lr 1e-4, head lr
  1e-4, wd 0.01, 5% warm-up, cosine to 10%, grad clip 1.0. Name order per clip per epoch from sha256(clip/train{ep}).
- **Step-0 check** (`--check 20`, `runs/lora/chk/check.json`): live VideoJev + LoRA (B=0) + hybrid head vs the same
  head on cached val states (order 0), 20 clips: max |diff| = **0.0**, top-1 agreement 100% → the live path is
  exactly the cached path.
- **Smoke train** (320 train clips, 20 steps, val 60 clips): runs end to end, loss 6.1 → 5.0, peak GPU memory
  **20.9 GB**, speed **2.8–3.2 s/clip** (inference is 0.7) → one epoch of 21,586 clips ≈ **17–19 h**.
- Decision for the 2-day budget: **1 epoch** first (rank 16), val (1 order) every 450 steps (1/3 epoch, ~30 min each),
  best-val checkpoint → val 3 orders + test 3 orders. ETA: training ~20 h, evals ~3 h. A second epoch / config is
  decided after that. Runner `run_lora.sh` (detached, resumable, 3 tries), log `runs/lora/B_r16.log`,
  markers `runs/LORA_DONE` / `LORA_FAILED`.
- Comparison points: hybrid `c_ep80` val 64.3 (3 orders) / test 51.5 (3 orders); its 1-order val is the `init` row
  of the training log.
- 03:28 init val (1 order, 2,417 clips, 33 min): **58.6** per-class mAP (head 74.5 / mid 64.1 / tail 52.8) — equals
  the cached `c_ep80` hybrid on val order 0 (58.58, recomputed on CPU) → full-val confirmation of the step-0 check.
  So the LoRA run must beat **58.6 at 1 order** (64.3 is the 3-order number). Training started 03:29.
- After launch, `train_lora.py` got a per-clip OOM skip in the training loop; it only takes effect if the run
  restarts (python had already loaded the script).
- Check 2026-11-22 10:19: first val after 1/3 epoch (step 450, 7,200 clips): **63.7** per-class mAP, 1 order
  (head 78.6 / mid 67.8 / tail 58.7) vs **58.6** at init → **+5.1 val**, every frequency group up (tail +5.9).
  Train loss ~6 → ~3.0. Speed 2.55 s/clip, peak memory 34.2 GB, no skips/crashes. Training ETA ~19:30, then val and
  test with 3 orders → results ~23:00 (earlier than the first estimate). Caveat: val gains of the trained heads
  shrank on test before (step 27), so the test number decides.
- **Training finished 2026-11-22 ~19:09** (1 epoch, 1,350 steps). Val per-class mAP, 1 name order:

  | checkpoint | mAP | head | mid | tail | top-1 F1 |
  |---|---|---|---|---|---|
  | init (= hybrid `c_ep80`) | 58.6 | 74.5 | 64.1 | 52.8 | 49.9 |
  | ⅓ epoch | 63.7 | 78.6 | 67.8 | 58.7 | 49.2 |
  | ⅔ epoch | 65.9 | 81.5 | 71.2 | 60.3 | 52.6 |
  | **1 epoch (best)** | **68.0** | 83.3 | 72.7 | 62.6 | 54.4 |

  → **+9.4 val** over the frozen-backbone hybrid; tail +9.8. Still rising at the end of the epoch (+2.1 in the last
  third) → a second epoch is likely to help (decide after test). Now: val 3 orders (started 19:09), then test 3 orders
  (the extra test look). ETA ~22:30.
- Val, 3 orders (19:09–20:49, 99 min): **69.5** per-class mAP (head 83.6 / mid 73.5 / tail 64.7), micro-AP 81.8 vs
  hybrid `c_ep80` 64.3 / 75.1 → **+5.2 per-class, +6.7 micro**. The gain shrinks from +9.4 (1 order) to +5.2 (3 orders)
  because order averaging adds +5.7 to the frozen hybrid but only +1.5 to LoRA: training with a fresh random name
  order per clip made LoRA much less sensitive to name order (a gain in itself: 1 forward ≈ 3 forwards).
- Test (3 orders) started 20:49; at the val rate (2.46 s/clip for 3 orders) 6,096 clips take ~4.2 h → **ETA ~01:00**
  (my earlier 22:30 estimate assumed ~1 s/clip; wrong).
- 2026-11-22 22:40 — Project explainer page (user request, made with the **archify** skill, github.com/tt-a1i/archify,
  cloned to the session scratchpad; Node 22 installed in a **separate conda env `archify`**, `videojev` untouched).
  Draft `ak_eval/.archify/explainer-animal-videojev-20261122-2240/candidate.archify.md` → `animal-videojev.html`
  (archify finalize: validate/deliver/check pass). Published privately as a Claude artifact:
  https://claude.ai/artifact/CAYfYmCVCK1b6KQgTxZebn . Content = origin, method, AK test results, LoRA B val, MammalNet,
  negative results, next steps; LoRA B test marked pending.
- 2026-11-22 23:00 — User found the archify page a poor fit; **redesigned by hand** as a research-report page
  (`ak_eval/docs/animal_videojev_report.html`), published to the **same artifact URL** (version 2). Sections: idea
  (VideoJev input layout, scoring vs generating), research questions with status, method (splits, rules, versions,
  timeline), AK test chart + head/mid/tail table, val→test gap chart, LoRA B curve + table (test pending), MammalNet
  table + per-behaviour chart, negative results, next steps. All charts drawn from the logged numbers.
  Data fix while building: MammalNet per-class generative accuracies are the 3rd tuple entry in `mn_eval.py` output
  (drinks 91, eats 90, nurses 89), not the 2nd (VideoJev 3-order).
- 2026-11-22 ~23:35 — Report artifact v3: added an architecture diagram (vision encoder → Qwen3.5-4B LM → option/decide states → hybrid head; frozen vs trained vs LoRA-B parts) and a retrained-head diagram (linear part + Jev cosine score → logit → sigmoid/BCE, gradient path; init and training settings).
- **LoRA B official test finished 2026-11-23 00:59** (the one extra test look, as agreed; 6,096 clips, 3 orders,
  4.2 h): **57.9 per-class mAP** (head 76.0 / mid 65.4 / tail 51.4), **micro-AP 77.7** vs hybrid (3-seed mean) 51.5 /
  70.9 → **+6.4 per-class, +6.8 micro**. Val→test drop for LoRA B: 69.5 → 57.9 = −11.6, the same size as the frozen
  heads' drop (~13) → the gap is a dataset property, not something LoRA changed; the val gain (+5.2) carried over to
  test in full (+6.4). Bootstrap vs hybrid seed 0 (LoRA's starting head) and val-tuned F1: `lora_test_compare.py`
  → `runs/lora/B_r16/test_compare.json` (running).
- 2026-11-23 11:33 — `lora_test_compare.py` finished → `runs/lora/B_r16/test_compare.json`. Paired bootstrap on
  official test, LoRA B − hybrid seed 0 (LoRA's starting head): **per-class mAP +6.52 [+4.75, +8.33]** (n=1000),
  **tail +6.35 [+3.52, +9.20]**, **micro-AP +6.82 [+6.47, +7.14]** (n=200) — all CIs exclude 0.
  F1 at the val-tuned threshold: 65.7 vs 60.4 (+5.4); top-1 F1 53.3 vs 49.7; top-2 F1 57.2 vs 52.9.

## Correction (2026-11-24) — head parameter count
Steps 24 and 26 called the hybrid a "~0.7M-param head". Counted from `runs/head/c_ep80/head.pt`: Jev part q+k
(2 × 2560→512) + scalar bias = 2,622,465; per-class linear part 2560→140 = 358,540; **total ≈ 2.98M trainable**
(~0.07 % of the 4B model). Linear-only head = 0.36M; pure Jev head A = 2.62M. Fixed inline in steps 24/26.
