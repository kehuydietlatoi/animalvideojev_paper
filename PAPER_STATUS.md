# Paper status — Animal-VideoJev (snapshot 2026-11-24)

Start here when writing. Full experiment log: `ak_eval/FINDINGS.md` (steps 1–30, every number, script and decision).
Plan and settled decisions: `PLAN.md`. Original motivation and paper idea: `HANDOFF.md`. Literature notes:
`ak_eval/docs/phase0_literature.md`. Report page (charts, diagrams): `ak_eval/docs/animal_videojev_report.html`
(also published privately at https://claude.ai/artifact/CAYfYmCVCK1b6KQgTxZebn; still shows LoRA B test as "pending").

## Final numbers (official AK action-recognition test, 6,096 clips, 127 active classes; test labels opened once per row)

Per-class mAP = official AK metric (`get_map`); micro-AP = what MSQNet/ARTEMIS report. Scores averaged over 3 name orders unless noted.

| model | trained params | per-class mAP | head / mid / tail | micro-AP | source |
|---|---|---|---|---|---|
| generative Qwen3.5-4B, zero-shot, sum log-prob (1 order) | 0 | 15.0 | 38.7 / 10.2 / 11.7 | 12.0 | `runs/final_test.json` → generative (step 25) |
| VideoJev-4B zero-shot (1 order) | 0 | 19.9 | 42.2 / 12.3 / 17.9 | 17.0 | step 25 |
| VideoJev-4B zero-shot (3 orders) | 0 | 21.6 | 43.4 / 13.5 / 20.0 | 18.0 | step 24 |
| A: VideoJev-style head trained | 2.62M | 35.1 | 64.0 / 44.2 / 25.8 | 66.2 | step 24 |
| fixed linear head | 0.36M | 47.8 | 64.9 / 53.5 / 42.2 | 65.5 | step 24 |
| **hybrid head (3 seeds)** | 2.98M | **51.5 ± 0.2** | 69.5 / 58.3 / 45.3 | **70.9 ± 0.3** | step 24 |
| **LoRA B (r16, LM only) + hybrid** | 29.9M LoRA + 2.98M | **57.9** | 76.0 / 65.4 / 51.4 | **77.7** | `runs/lora/B_r16/test_compare.json` (step 30) |

Significance (paired clip bootstrap): hybrid − linear +3.6 [+2.1, +5.0]; VideoJev zero-shot − generative +4.9 [+3.4, +6.2]
per-class, +5.0 [+4.6, +5.4] micro; LoRA B − hybrid s0 +6.5 [+4.8, +8.3] per-class, tail +6.4 [+3.5, +9.2], micro +6.8 [+6.5, +7.1].
Speed (AK, GPU idle): VideoJev 0.70 s/clip vs generative 1.28 → 1.8×. MammalNet (long clips): 1.07×.

Literature: AK paper (CVPR 2022) per-class mAP I3D 16.5 / SlowFast 20.5 / X3D-CE 25.3 / best (X3D EQL) 30.6.
MSQNet 73.1 = **micro-AP** (verified in its code). ARTEMIS line 77–82: metric **unverified**. EthoCLIP AK numbers: **not fetched**.

MammalNet zero-shot (12 behaviours, 666 clips both models scored, of a random 695-clip ~18 % subset of the test split;
clip list `ak_eval/mammalnet/used_test_clips_695.txt`): VideoJev 67.9 top-1 / 69.0 mAP vs generative 70.6 / 71.1;
difference −2.7 [−5.3, 0.0] (tie/slightly worse). `runs/mn_eval.json`.

Val numbers (steps 15–22) are optimistic by ~11–13 per-class points: AK's official test split is shifted from train
(step 27: k-NN with no training shows the same drop; domain probe AUC test 0.64 vs val 0.50). Use test numbers only.

## Claims and how strong they are

| claim | evidence | strength |
|---|---|---|
| A frozen VideoJev-4B + ~3M-param head is a strong animal-behaviour recogniser | 51.5 / 70.9 vs AK-paper best 30.6 | solid |
| LoRA on the language model adds a lot | 57.9 / 77.7, +6.5 significant; micro above MSQNet 73.1 | solid, but 1 seed / 1 config / 1 epoch |
| The scorer beats its own generative backbone zero-shot | AK +4.9 sig, 1.8× faster; MammalNet tie | must be stated with the qualification |
| AK's official test split is distribution-shifted from train | step 27 (k-NN, domain probe), step 28 | good secondary finding |
| Negative results | open-vocab head forgets unseen names (step 18); ACE playbook breaks trained heads (step 21) | discussion / limitations |

Story (step 29 takeaway): lead with cheap adaptation of a frozen candidate-scoring video LLM; scoring vs generating
is a supporting, qualified result. Open-vocab headline from PLAN.md was dropped (closed-set decision 2026-11-20).

## Gaps before submission (priority order)

1. **Backbone control missing.** All trained heads use VideoJev states. Run the same linear/hybrid head on the
   original Qwen3.5-4B states (one cache pass + `train_head.py`, ~half a day GPU). If it matches, the paper is about
   frozen video-LLM features, not candidate scoring.
2. **No trained generative baseline** (LoRA-tuned Qwen3.5-4B; skipped in step 30). Run it, or restrict the
   scoring-vs-generating claim to zero-shot.
3. **SOTA table unverified:** ARTEMIS-line metric and EthoCLIP AK numbers — download the PDFs manually. Decides
   whether LoRA B's 77.7 micro-AP is near SOTA.
4. **LoRA B robustness:** second seed or second epoch (val was still rising at the end of epoch 1).
5. Limitations to state: MammalNet subset (695/3,841 clips), one backbone (4B), related-work items mostly checked at
   abstract / third-party-summary level (need primary sources), no venue/deadline chosen yet.

## What is NOT in this repo (only on the workstation)
- `ak_eval/runs/**/*.pt` (55 checkpoints incl. hybrid seeds `c_ep80*`, LoRA B `last.pt`) and `*.npy` score arrays
  (61, incl. LoRA B per-clip val/test scores) — ~1.4 GB. Needed to recompute bootstraps / per-clip analyses.
- `ak_eval/cache/` (42 GB frozen features), `models/` (VideoJev-4B, Qwen3.5-4B), AK and MammalNet videos.
- All numbers needed for writing ARE in the repo (JSON / logs / FINDINGS).
