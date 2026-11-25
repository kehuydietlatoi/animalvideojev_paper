# Academic Integrity Verification Report — Stage 4.5 (FINAL-CHECK), data-and-claims part

## Verification Mode
Final Verification (Mode 2, Stage 4.5). Scope of this part: Phase C (data verification, C1 cross-referencing against the
authors' own records, C2 internal consistency) and Phase E (100 % of quantitative / factual claims about the authors'
own work), Mode-6 methods check, and the 7-mode failure checklist. References (Phase A/B/D) are handled by the
reference part and are out of scope here.

Manuscript: `paper/main.tex` (revision 1, 2026-11-24). Evidence (read-only, nothing modified):
`ak_eval/FINDINGS.md` (steps 1–30 + correction), `runs/final_test.json`, `runs/speed_vj.json`, `runs/mn_eval.json`,
`runs/mn_speed.json`, `runs/gap_diag.json`, `runs/tv_eval.json`, `runs/lora/B_r16/{test_compare,config,metrics}.json`,
`runs/step16.log`, `runs/step17.log`, `runs/step22.log`, `runs/unseen_seed0_summary.txt`, plus `runs/cache.log`,
`runs/test_cache.log`, `runs/gen.log`, `runs/gen_test/scores.jsonl`, `runs/phase1_zs_val/metrics.json`,
`runs/head/*/metrics.json`, `manifests/phase1/summary.json`, `manifests/ak_official_actions.json`, and the scripts
`train_head.py`, `train_lora.py`, `cache_feats.py`, `gen_baseline.py`, `metrics.py`, `phase1_splits.py`, `gap_diag.py`,
`zs_val.py`, `speed_vj.py`, `final_test.py`. All JSON read with `python -I`. The %-comments in main.tex were used only as
pointers; every value was re-derived from the records.

## Verdict
**FAIL** — 0 SERIOUS, 2 MEDIUM, 13 MINOR. Every reported number traces to a saved record (no hallucinated or
unverifiable result; 0 MAJOR_DISTORTION, 0 UNVERIFIABLE). The FAIL comes from two Methods/Protocol sentences that do not
describe what was run (IL-MEDIUM-1 seeds, IL-MEDIUM-2 test-label history) → Mode 6 SUSPECTED. Both are wording fixes;
no number changes.

## Verification Summary

| Category | Total | Passed | Issues |
|----------|-------|--------|--------|
| Reference Existence / Bibliographic / Ghost / Context (A–B) | — | — | out of scope (reference part) |
| Statistical Data Accuracy (C1, own records) | 99 claims | 90 VERIFIED | 9 MINOR_DISTORTION |
| Internal Consistency (C2) | 31 cross-checks | Pass with notes | 3 minor inconsistencies (IL-MINOR-4, -9, -12) |
| Methods fidelity (Mode 6) | 38 items | 34 match | 2 MEDIUM, 2 MINOR |
| Originality (D1/D2) | — | — | out of scope |
| Claim Verification (E), 100 % | 99 | 90 | 9 MINOR_DISTORTION, 0 MAJOR, 0 UNVERIFIABLE |

## Phase E: Claim Verification Results

| Verdict | Claim Count | Proportion |
|---------|------------|-----------|
| VERIFIED | 90 | 90.9 % |
| MINOR_DISTORTION | 9 | 9.1 % |
| MAJOR_DISTORTION | 0 | 0 % |
| UNVERIFIABLE | 0 | 0 % |
| UNVERIFIABLE_ACCESS | 0 | 0 % |

Literature numbers of other works (MSQNet 73.1, AnimalMotionCLIP 74.6, ARTEMIS 79.8, AK-paper Table 2) are checked here
only for consistency with the authors' notes (FINDINGS step 11, `docs/stage1_research_brief.md`); source verification of
those belongs to the reference part. The ARTEMIS "released code computes micro-AP" statement is not in FINDINGS (which
says "metric unverified", steps 19/24/26); its only support is `paper/integrity_report_stage2.5.md` IL-MINOR-1
(`artemis_code/main.py`, `average='micro'`), which also notes the ensemble script was not read — flagged to the
reference part, not counted here.

---

## Issue List (Sorted by Severity)

### SERIOUS (Must Fix)
None.

### MEDIUM (Must Fix)

| ID | # | Category | Location | Issue Description | Correct Information | Source |
|----|---|----------|----------|------------------|--------------------|----|
| IL-MEDIUM-1 | 1 | Methods (Mode 6) | §4 Protocol, l.216 "Seed variation covers head initialisation only, on a fixed cache" | Initialisation does not vary with the seed. Hybrid: q, k, bias loaded from the VideoJev-4B checkpoint, per-class part `nn.init.zeros_`; linear head also zero-init. The seed only sets `torch.manual_seed`, which drives `torch.randperm` mini-batch order (no dropout in the final recipe). So the ±0.2 / ±0.3 reflect mini-batch order, not initialisation. | "Seed variation covers mini-batch order only (initialisation is deterministic: VideoJev weights plus zero-initialised per-class part), on a fixed cache." | `train_head.py` l.46 (seed), l.113–131 (JevHead init: VJ weights, `zeros_` on `lin`), l.148–150 (LinearHead zeros), l.190 (`torch.randperm`); `runs/head/c_ep80{,_s1,_s2}/metrics.json` args differ only in `seed`, `dropout` 0.0 |
| IL-MEDIUM-2 | 2 | Protocol (Mode 6) | §4 Protocol l.212–213 "All design choices were made on validation. The test labels were opened once for the frozen recipes (zero-shot, …)"; §3.2 l.135 "on our validation split we chose 8 fps … 4 fps otherwise" | Before the Phase-1 protocol, zero-shot VideoJev was scored with official-test labels: steps 7–10 on `test[520:1120]` (600 clips; the fps sweep of step 9 picked "8 fps if <10 s" there) and step 11 on 2,802 official test clips (4 fps for long clips chosen by the user then). Step 12 re-ran the fps choice on val and got the same rule, and declared the earlier test numbers exploratory, so no reported number is contaminated — but "opened once" and "all design choices were made on validation" are not accurate as history. | Disclose: "Before fixing the protocol, an exploratory zero-shot pass on part of the official test split suggested the frame-rate rule; we re-selected it on validation (same rule) and treat those runs as exploratory. Trained heads saw test labels once (LoRA a second time)." | FINDINGS steps 7, 9 (rule chosen on test[520:1120]), 11 (2,802 test clips, fps rule, "user choice"), 12 ("the step-11 test number and the fps rule picked on test[520:1120] are now treated as exploratory"; val re-selection table) |

### MINOR (Recommended Fix)

| ID | # | Category | Location | Issue Description | Suggestion |
|----|---|----------|----------|------------------|----|
| IL-MINOR-1 | 1 | Claim (E) | §3.2 l.137 "between two random orders, the zero-shot top-1 behaviour agrees on only 49.6 %" | The two orders were the canonical index order (A) and one fixed random permutation (B), not two random orders. 49.6 % (`order_top1_agree` 0.496) and 33/37 % are correct. | "between the canonical and a random name order" |
| IL-MINOR-2 | 2 | Claim (E) | §5.4 l.396 "separates test clips (AUC ≈0.64)" | Train-vs-test AUCs 0.6205 / 0.6466 / 0.6357 → mean 0.634 → ≈0.63 (FINDINGS step 27 also says ≈0.63). Table 3 range 0.62–0.65 is correct. | "AUC ≈0.63" |
| IL-MINOR-3 | 3 | Claim (E) | §5.1 l.287 "averaging three orders adds 5.7 points to the frozen hybrid but only 1.5 to the LoRA model" | 5.7 = 3-seed mean 64.3 − seed-0 one-order 58.6 (mixed). Like-for-like seed 0: 64.18 − 58.58 = 5.60 → 5.6 (`final_test.json` hybrid s0 val 0.6418; `B_r16/metrics.json` init 0.5858). LoRA 69.50 − 68.00 = 1.50 ✓. | "adds 5.6 points to the frozen hybrid (seed 0)" |
| IL-MINOR-4 | 4 | Rounding / C2 | Table 3 A row "Drop 5.0"; §5.4 l.392 "A loses 5" | Exact 0.4008 − 0.3514 = 4.94 → 4.9; 5.0 is the difference of the rounded cells. All other drops in Table 3 are computed from exact values (−0.49, 13.09, 13.15, 12.80, 11.63). | 4.9 (or note that drops are differences of rounded values) |
| IL-MINOR-5 | 5 | Claim (E) | §5.1 l.281 "With a single name order, the hybrid scores 47.6 … and 68.4 micro-AP" | Correct values, but they are seed 0 (`c_ep80`) only, while the surrounding "hybrid" numbers are 3-seed means. | add "(seed 0)" |
| IL-MINOR-6 | 6 | Claim (E) | §5.3 l.343 "encoding long clips (median segment 40 s)" | 40 s is the median over the full MammalNet test annotation set; the 695-clip subset actually used has median 36 s (FINDINGS step 29: "median 36 s, max 535 s"). | "median 36 s" or "median ≈40 s in the full test split" |
| IL-MINOR-7 | 7 | Claim (E) / caption | Table 2 caption and s/clip rows; §4 l.216–217 "Throughput is measured … with no other load" | Speed rows are not on the clip sets named in the caption: AK = first 200 test clips minus 5 warm-up (n = 195, `speed_vj.json`); MammalNet = 60 random common clips (`mn_speed.json` n = 60); generative times are taken from the main scoring runs, not re-measured side by side. The generative AK timings of those first clips overlapped with `final_test.py` (on `cuda`, 16:23–16:50; gen test started 16:22:54, `runs/gen.log`). My check: a time-vs-prefix-tokens fit on clips 200–6,096 predicts 1.260 s for clips 5–200 vs 1.276 s measured (≈1 % effect), so 1.8× stands. | Caption: "s/clip on 195 AK test clips and 60 MammalNet clips; generative times from the scoring run". Soften "no other load" for the generative AK timing or note the ≈1 % effect. |
| IL-MINOR-8 | 8 | Protocol / caption | §4 l.215 "1,000 resamples unless noted"; Table 2 micro-AP CI; §5.1 l.285 LoRA micro-AP CI | AK zero-shot micro-AP CI used 300 resamples (`final_test.json` key "VJ0 - gen microAP (300)"); LoRA micro-AP CI used 200 (`test_compare.json` `n: 200`). Neither is noted. | Note "(300 resamples)" in Table 2 and "(200 resamples)" in §5.1 |
| IL-MINOR-9 | 9 | Internal consistency | §4 Metrics l.208 "On MammalNet we report top-1 accuracy, mean class accuracy and 12-class mAP" | Mean class accuracy is never reported (Table 2 has top-1, mAP, speed). Records: VJ 60.1, gen 63.3, Δ −3.2 [−8.5, +1.0] (`mn_eval.json`). | Add the row or drop it from Metrics |
| IL-MINOR-10 | 10 | Methods detail | §3.2 l.132–133 softmax pilot "on 400 training clips (26.0 vs. 28.9)" | Numbers correct (step 5: 0.260 vs 0.289), but the pilot used ACE's 139-name list (72 active classes) and pre-Phase-1 settings, while the paragraph describes the 140 official names. | "(pilot, 400 training clips, ACE's 139-name list)" |
| IL-MINOR-11 | 11 | Methods detail | §3.3 l.165–166 "Loss, learning rate and epochs were chosen per head on validation: hybrid … 80 epochs" | 160 epochs scored higher on val (65.4, 1 seed, best epoch 100) but 80 was kept to limit selection bias (step 22 reading). Not a pure val-max choice. | "80 epochs (160 gave +1.1 on val with one seed; not adopted)" |
| IL-MINOR-12 | 12 | Claim (E) | §5.4 l.408 "The LoRA model's drop (11.6) matches the frozen heads'" | Frozen per-class heads drop 13.15 (linear) and 12.80 (hybrid); k-NN 13.09; A 4.94. 11.6 is 1.2–1.6 points smaller: similar, not equal. | "is of similar size to the frozen heads' (12.8–13.2)" |
| IL-MINOR-13 | 13 | Methods detail | §3.2 l.131 "all 140 official behaviour names, unedited" | `cache_feats.py` l.27 / `train_lora.py` l.53 normalise every name to end with one "." (`rstrip('.') + '.'`); `gen_baseline.py` l.26 strips the period. Wording is otherwise right (no rewording or synonyms). | "verbatim (VideoJev's option format ends each name with a period)" |

---

## Claim-by-claim table (Phase C1 / E, 100 %)

Notation: values from records ×100 where they are fractions. "Src" = file / step. All rounding checked to one decimal.

### Abstract and Introduction

| # | Claim (location) | Paper | Record (exact) | Src | Verdict |
|---|---|---|---|---|---|
| E1 | Hybrid head size (abstract, intro, concl.) | 3.0M | 2,622,465 + 358,540 = 2,981,005 | FINDINGS Correction 2026-11-24, step 15 | VERIFIED |
| E2 | Hybrid test per-class mAP, 3 seeds (abs., intro, Tab.1, §5.1, concl.) | 51.5 ± 0.2 | seeds 51.41 / 51.36 / 51.81; mean 51.53, sample sd 0.25 (`hybrid_mean_std` [0.5153, 0.0025]) | final_test.json | VERIFIED (0.25→0.2 acceptable; sd recomputed 0.247) |
| E3 | "trained in minutes" (abs., §3.3 "a few minutes", concl.) | minutes | 40-ep runs 1–2 min, 80-ep c_ep80 run 11:39:42→11:42:00 ≈ 2.3 min | step22.log timestamps; step 15 | VERIFIED |
| E4 | Best 2022 baseline (abs., intro) | 30.6 | X3D+EQL 30.55 (LDAM-DRW 30.54) | FINDINGS step 11 (AK Tab.2) | VERIFIED |
| E5 | "most of this is a per-class linear readout" | — | linear 47.83 of hybrid 51.53; 26.2 of 29.9 points gained over zero-shot (88 %) | final_test.json | VERIFIED |
| E6 | LoRA per-class mAP (abs., intro, Tab.1, §5.1, concl.) | 57.9 | 57.87 | test_compare.json lora_B | VERIFIED |
| E7 | LoRA micro-AP (intro, Tab.1, §5.1) | 77.7 | 77.65 | test_compare.json | VERIFIED |
| E8 | Micro vs per-class differ by >30 points for the same model (abs., intro, §5.5) | >30 | head A 66.19 − 35.14 = 31.05 (hybrid 19.4, LoRA 19.8, linear 17.6) | final_test.json | VERIFIED (holds for A, the example the paper gives in §5.5) |
| E9 | Random val overstates test by 11–13 points for per-class heads and k-NN (abs., intro, §5.4) | 11–13 | linear 13.15, hybrid 12.80, LoRA 11.63, k-NN 13.09 | final_test.json, gap_diag.json, test_compare.json | VERIFIED |
| E10 | Zero-shot VideoJev − generative on AK (abs., intro, Tab.2, §5.3) | +4.9 | point 19.86 − 14.98 = 4.88; bootstrap mean 4.84 | final_test.json generative | VERIFIED |
| E11 | "slightly worse on a MammalNet subset" (abs., intro, concl.) | — | top-1 −2.70 [−5.26, 0.00], mAP −2.14 [−5.95, +1.73] | mn_eval.json | VERIFIED |
| E12 | 94 of 140 behaviours in tail (<100 samples) (intro) | 94 | segment counts tail 94 / middle 29 / head 17 | manifests/ak_official_actions.json; FINDINGS step 11 | VERIFIED |
| E13 | Linear head test (intro, Tab.1, §5.1, §5.2) | 47.8 | 47.83 | final_test.json | VERIFIED |
| E14 | "3 seeds" (intro) | 3 | c_ep80, c_ep80_s1, c_ep80_s2 | runs/head; final_test.json | VERIFIED |
| E15 | Speed ratio, one name order (intro, Tab.2, §5.3) | 1.8× | 1.2757 / 0.6988 = 1.826 (n = 195) | speed_vj.json | VERIFIED (see IL-MINOR-7 for caption) |
| E16 | "VideoJev … not evaluated on action recognition" (intro) | — | VideoJev paper names action recognition as future work | FINDINGS lit. scan 2026-11-09 | VERIFIED (author note; external) |

### §3 Method (numerical claims; settings are in the Mode-6 table)

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E17 | Softmax vs raw logits pilot, 400 training clips | 26.0 vs 28.9 | 0.260 vs 0.289 | FINDINGS step 5 | VERIFIED (detail: IL-MINOR-10) |
| E18 | AK clip median length | 3.7 s | "median 3.7 s, 86 % < 10 s" | FINDINGS step 9 | VERIFIED |
| E19 | VideoJev default 2 fps | 2 fps | "The 2 fps default suits long-video benchmarks" (step-10 assessment); baseline rows at 2 fps | FINDINGS steps 7–10 | VERIFIED (against the authors' log; the VideoJev repo is not in the evidence set) |
| E20 | Top-1 agreement between two orders | 49.6 % "two random orders" | `order_top1_agree` 0.496 between canonical order A and fixed random permutation B | runs/phase1_zs_val/metrics.json; zs_val.py l.22–23 | MINOR_DISTORTION (IL-MINOR-1) |
| E21 | Top-1 in first 20 names | 33–37 % vs expected 14 % | 33 % (A) / 37 % (B); 20/140 = 14.3 % | FINDINGS step 12 | VERIFIED |
| E22 | Cache reproduces live logits | |Δ| = 0 on 200 clips per split | train / val / test: "max 0.0000, top-1 agreement 1.0000, checked 200" | cache.log l.229–230, l.246–247; test_cache.log | VERIFIED |
| E23 | Cache GPU time | ≈11 GPU-h | train 16:22:54→~21:46 (20,800 clips × 0.93 s ≈ 5.37 h) + retries ≈0.07 h + resume 00:10:18→00:22:58 (0.21 h) + val 4,812 s (1.34 h) + test 12,930 s (3.59 h) = **10.6 h** | cache.log, test_cache.log | VERIFIED |
| E24 | Cache disk | 34 GB for 30K clips | per name order 140×2560×2 B + 2560×2 B ≈ 0.722 MB; orders 21,587 + 3×2,417 + 3×6,096 = 47,126 → **34.0 GB** (decimal); FINDINGS estimates 15.5 + 5.2 + 13 = 33.7 GB; clips 21,587 + 2,417 + 6,096 = 30,100 | cache_feats.py shapes; FINDINGS steps 13, 23 | VERIFIED (computed; cache directory itself not in the evidence copy) |
| E25 | Head A params | 2.62M | 2,622,465 | FINDINGS step 15 / Correction | VERIFIED |
| E26 | Linear params | 0.36M | 358,540 | idem | VERIFIED |
| E27 | Hybrid params | 2.98M | 2,981,005 | idem | VERIFIED |
| E28 | LoRA trainable params | 29.9M | 29,908,992 | B_r16/config.json `n_lora_params` | VERIFIED |
| E29 | LoRA training time | ≈16 h | wall 03:29→~19:09 = 15.7 h (incl. 3 in-run val passes); `train_seconds` 54,459 = 15.1 h | FINDINGS step 30; B_r16/metrics.json | VERIFIED |
| E30 | LoRA peak memory | 34 GB | 34.2 GB | FINDINGS step 30 | VERIFIED |
| E31 | Branched-cache vs full forward | ≤0.007 | "Δ ≤ 0.007 on 3 classes, bf16" | FINDINGS step 23 | VERIFIED |
| E32 | Sum vs mean log-prob give identical per-class mAP; sum better micro-AP | — | test: both 14.98 per-class; micro 12.01 vs 7.04 | final_test.json generative | VERIFIED |

### §4 Setup

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E33 | Official train size | 24,004 | 21,587 + 2,417 = 24,004 | summary.json | VERIFIED |
| E34 | Val size | 2,417 | 2,417 | summary.json; val.jsonl | VERIFIED |
| E35 | Train size, one corrupt video skipped | 21,587 (1 skipped) | 21,587 in manifest; 21,586 cached, `ZAKHHVKA` skipped | summary.json; cache.log l.228 | VERIFIED |
| E36 | No source-video ids | — | "AK ships no source-video ids" | FINDINGS steps 24, 27 | VERIFIED |
| E37 | Test size; 127 active | 6,096; 127 | n_test 6096, active_test_classes 127 | final_test.json; summary.json | VERIFIED |
| E38 | MammalNet subset | 695 of 3,841; first 70 GB | 3,841 test clips; stream stopped at 70 GB; 695 clips cut | FINDINGS step 29; mn_eval.json n_zs 695 | VERIFIED |
| E39 | Segment sizes head 17 / middle 29 / tail 94 | — | 17 / 29 / 94 | ak_official_actions.json | VERIFIED |
| E40 | Per-class mAP averaged over classes with ≥1 positive, segments likewise | — | `get_map` drops all-zero columns; segments call `get_map` on subsets | metrics.py l.18–24, l.54–56 | VERIFIED |
| E41 | Micro-AP pools all clip–behaviour pairs | — | `average_precision_score(Y.ravel(), S.ravel())` | metrics.py l.57 | VERIFIED |
| E42 | Test opened once for frozen recipes, once more for LoRA | — | see IL-MEDIUM-2 (zero-shot scored on test in steps 7–11 before the protocol) | FINDINGS steps 7–12, 24, 30 | → Mode-6 table (MEDIUM) |
| E43 | Bootstrap 1,000 unless noted, 95 % CIs | — | 1,000 for per-class CIs; 300 (AK zs micro), 200 (LoRA micro) not noted | final_test.json; test_compare.json | → IL-MINOR-8 |

### Table 1 (official test) — every cell

| # | Row | Paper (mAP / H / M / T / micro) | Record (exact ×100) | Src | Verdict |
|---|---|---|---|---|---|
| E44 | I3D CE | 16.5 / 46.4 / 20.7 / 12.3 / – | 16.48 / 46.39 / 20.68 / 12.28 | FINDINGS step 11 | VERIFIED |
| E45 | SlowFast CE | 20.5 / 54.5 / 27.7 / 15.1 | 20.46 / 54.52 / 27.68 / 15.07 | idem | VERIFIED |
| E46 | X3D CE | 25.3 / 60.3 / 36.2 / 18.8 | 25.25 / 60.33 / 36.19 / 18.83 | idem | VERIFIED |
| E47 | X3D EQL | 30.6 / 63.3 / 38.6 / 25.1 | 30.55 / 63.33 / 38.62 / 25.09 | idem | VERIFIED |
| E48 | MSQNet / AnimalMotionCLIP / ARTEMIS micro | 73.1 / 74.6 / 79.8 | 73.10 / 74.63 / 79.82 (authors' notes) | FINDINGS 2026-11-09 note; docs/stage1_research_brief.md | VERIFIED vs notes (source check: reference part) |
| E49 | Qwen3.5-4B generative, 1 order | 15.0 / 38.7 / 10.2 / 11.7 / 12.0 | 14.98 / 38.71 / 10.20 / 11.71 / 12.01 | final_test.json generative sum | VERIFIED |
| E50 | VideoJev zero-shot, 1 order | 19.9 / 42.2 / 12.3 / 17.9 / 17.0 | 19.86 / 42.22 / 12.28 / 17.88 / 17.00 | final_test.json "VideoJev zero-shot, order 0" | VERIFIED |
| E51 | VideoJev zero-shot, 3 orders | 21.6 / 43.4 / 13.5 / 20.0 / 18.0 | 21.61 / 43.37 / 13.51 / 19.95 / 17.99 | final_test.json | VERIFIED |
| E52 | A | 35.1 / 64.0 / 44.2 / 25.8 / 66.2 | 35.14 / 64.04 / 44.18 / 25.83 / 66.19 | final_test.json | VERIFIED |
| E53 | Linear | 47.8 / 64.9 / 53.5 / 42.2 / 65.5 | 47.83 / 64.90 / 53.50 / 42.22 / 65.46 | final_test.json | VERIFIED |
| E54 | Hybrid 3 seeds | 51.5±0.2 / 69.5 / 58.3 / 45.3 / 70.9±0.3 | 51.53±0.25 / 69.48 / 58.27 / 45.34 / 70.88±0.33 | final_test.json hybrid_mean_std | VERIFIED |
| E55 | LoRA + hybrid | 57.9 / 76.0 / 65.4 / 51.4 / 77.7 | 57.87 / 76.02 / 65.36 / 51.38 / 77.65 | test_compare.json | VERIFIED |
| E56 | Caption: 6,096 clips, 127 active; 3 orders unless ¹; ‡ one seed, second look | — | consistent with final_test.json, test_compare.json, B_r16/config.json (seed 0, orders 3) | — | VERIFIED |

### §5.1–5.2

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E57 | Zero-shot 21.6 between SlowFast and X3D | 20.5 < 21.6 < 25.3 | ✓ | final_test.json; step 11 | VERIFIED |
| E58 | Tail rises 20.0 → 45.3 | — | 19.95 → 45.34 | final_test.json | VERIFIED |
| E59 | Hybrid micro 70.9 < MSQNet 73.1 | — | 70.88 | final_test.json | VERIFIED |
| E60 | Hybrid − linear, mean | +3.7 | 51.53 − 47.83 = 3.70 | final_test.json | VERIFIED |
| E61 | Hybrid s0 − linear bootstrap | +3.6 [+2.1, +5.0] | 0.0358 [0.0210, 0.0496] (1,000) | final_test.json bootstrap | VERIFIED |
| E62 | Hybrid − linear micro | +5.4 | 70.88 − 65.46 = 5.42 | final_test.json | VERIFIED |
| E63 | One-order hybrid / linear test | 47.6, 68.4 / 45.0, 63.8 | c_ep80 47.60 / 68.43; linear_asl_e40 44.96 / 63.85 | tv_eval.json | MINOR_DISTORTION (seed 0 not stated; IL-MINOR-5) |
| E64 | LoRA − 3-seed hybrid mean | +6.3 per-class, +6.8 micro | 57.87 − 51.53 = 6.34; 77.65 − 70.88 = 6.77 | test_compare.json; final_test.json | VERIFIED (FINDINGS' "+6.4" was from rounded values; paper is correct) |
| E65 | LoRA − hybrid s0 per-class | +6.5 [+4.8, +8.3] | 6.52 [4.75, 8.33] (n = 1,000) | test_compare.json | VERIFIED |
| E66 | … tail | +6.4 [+3.5, +9.2] | 6.35 [3.52, 9.20] (n = 1,000) | test_compare.json | VERIFIED |
| E67 | … micro | +6.8 [+6.5, +7.1] | 6.82 [6.47, 7.14] (n = 200) | test_compare.json | VERIFIED (resample count not noted, IL-MINOR-8) |
| E68 | LoRA run: one more pass, fresh order, other lr/batch, single seed | — | 1 epoch, sha256 per clip/epoch order, lr 1e-4, accum 16, seed 0 | B_r16/config.json; train_lora.py | VERIFIED |
| E69 | Val mAP still rising at end of epoch | — | 58.58 → 63.71 → 65.92 → 68.00 | B_r16/metrics.json curve | VERIFIED |
| E70 | 3-order averaging adds 5.7 (hybrid) vs 1.5 (LoRA) on val | 5.7 / 1.5 | seed 0: 64.18 − 58.58 = 5.60; LoRA 69.50 − 68.00 = 1.50 | final_test.json; B_r16/metrics.json; test_compare.json | MINOR_DISTORTION (IL-MINOR-3) |
| E71 | LoRA micro 77.7 above MSQNet / AMCLIP, below ARTEMIS 79.8 | — | 77.65 vs 73.1 / 74.6 / 79.8 | — | VERIFIED |
| E72 | A test 35.1 weakest trained; gap mid 44.2 vs 53.5, tail 25.8 vs 42.2, head level (64.0 vs 64.9) | — | 44.18 / 53.50; 25.83 / 42.22; 64.04 / 64.90 | final_test.json | VERIFIED |
| E73 | Val ablation: random-init A 40.6; wide 2,560 40.6; learned scale 40.7; no ℓ2 44.2; no-norm + wide + residual 49.1; linear 61.0 | — | best-of-lr: 40.59; 40.57; 40.65; 44.23; 49.14; 60.98 | step17.log; final_test.json val | VERIFIED (learned-scale run is VideoJev-initialised, the 49.1 run is also wide; wording acceptable) |
| E74 | Hybrid best frozen model in every segment on test | — | 69.5 / 58.3 / 45.3 vs linear 64.9 / 53.5 / 42.2 | final_test.json | VERIFIED |

### Table 2 and §5.3

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E75 | AK per-class 15.0 / 19.9, Δ +4.9 [+3.4, +6.2] | — | 14.98 / 19.86; CI [3.42, 6.25] | final_test.json generative.bootstrap | VERIFIED |
| E76 | AK tail 11.7 / 17.9 | — | 11.71 / 17.88 | idem | VERIFIED |
| E77 | AK micro 12.0 / 17.0, Δ +5.0 [+4.6, +5.4] | — | 12.01 / 17.00; 4.99 [4.59, 5.37] (300 resamples) | idem | VERIFIED (resamples, IL-MINOR-8) |
| E78 | AK s/clip 1.28 / 0.70 | — | 1.2757 / 0.6988 (n = 195) | speed_vj.json | MINOR_DISTORTION (caption clip set / load, IL-MINOR-7) |
| E79 | MN top-1 70.6 / 67.9, Δ −2.7 [−5.3, 0.0] | — | 70.57 / 67.87; −2.70 [−5.26, 0.00] (n = 666) | mn_eval.json | VERIFIED |
| E80 | MN 12-class mAP 71.1 / 69.0, Δ −2.1 [−6.0, +1.7] | — | 71.14 / 69.00; −2.14 [−5.95, +1.73] | mn_eval.json | VERIFIED |
| E81 | MN s/clip 7.03 / 6.56, 1.07× | — | 7.031 / 6.560, ratio 1.0719 (n = 60) | mn_speed.json | MINOR_DISTORTION (n = 60 not 666, IL-MINOR-7) |
| E82 | MN caption: 666 common clips | 666 | n_clips 666 | mn_eval.json | VERIFIED |
| E83 | 3-order averaging costs about 2–2.5 s per clip | 2–2.5 s | val cache 1.99 s/clip, test cache 12,930/6,096 = 2.12 s/clip, LoRA val 2.46 s/clip | cache.log; test_cache.log; step 30 | VERIFIED |
| E84 | MN median segment 40 s | 40 s | full test annotations median 40 s; the 695-clip subset 36 s | FINDINGS step 29 | MINOR_DISTORTION (IL-MINOR-6) |
| E85 | 29 clips > 168K tokens only VideoJev processed; 65.5 top-1 on them; 67.8 on all 695 | — | n 29, min_tokens 168,090, top-1 65.52; all 695: 67.77 | mn_eval.json | VERIFIED |

### §5.4 pitfalls, Table 3

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E86 | MSQNet micro-AP via `MultilabelAveragePrecision(average='micro')` | — | "verified in code" | FINDINGS step 19 | VERIFIED vs log (ARTEMIS part: see note above) |
| E87 | A 35.1 per-class vs 66.2 micro; 65.5 linear micro; 12.7 points lower per class | — | 35.14 / 66.19 / 65.46; 47.83 − 35.14 = 12.69 | final_test.json | VERIFIED |
| E88 | Table 3 rows (val / test / drop): ZS 21.1 / 21.6 / −0.5; k-NN 54.0 / 40.9 / 13.1; A 40.1 / 35.1 / 5.0; linear 61.0 / 47.8 / 13.2; hybrid 64.3 / 51.5 / 12.8; LoRA 69.5 / 57.9 / 11.6 | — | 21.12/21.61/−0.49; 53.97/40.88/13.09; 40.08/35.14/**4.94**; 60.98/47.83/13.15; 64.33 (3-seed mean)/51.53/12.80; 69.50/57.87/11.63 | final_test.json; gap_diag.json knn; test_compare.json | VERIFIED except A drop → MINOR_DISTORTION (IL-MINOR-4) |
| E89 | Domain probe AUC val 0.49–0.51, test 0.62–0.65 (Tab.3); text "AUC 0.50" / "≈0.64" | — | val 0.4927 / 0.4954 / 0.5090 (mean 0.499); test 0.6205 / 0.6466 / 0.6357 (mean 0.634) | gap_diag.json | Table VERIFIED; "≈0.64" MINOR_DISTORTION (IL-MINOR-2) |
| E90 | Hybrid val tail 60.0–61.2 vs test 45.3; head 76.7–76.9 vs 69.5 | — | tail 60.18 / 60.00 / 61.19; head 76.76 / 76.65 / 76.91; test 45.34 / 69.48 | final_test.json | VERIFIED |
| E91 | Median nearest-train cosine val 0.743 vs test 0.742 | — | val 0.743, test 0.742 (train 0.750) | FINDINGS steps 24, 27 (not stored in gap_diag.json) | VERIFIED vs log |
| E92 | Adversarial val narrowed the gap 11 → 9 and lowered test | — | gaps 11.06 / 11.28 (random) → 9.21 / 8.82 (test-like); test 47.14 → 45.16 (hybrid), 44.52 → 41.42 (linear); one order | tv_eval.json | VERIFIED |
| E93 | Val ranks hybrid > linear > A > zero-shot on both splits | — | val 64.3 > 61.0 > 40.1 > 21.1; test 51.5 > 47.8 > 35.1 > 21.6 | final_test.json | VERIFIED |
| E94 | LoRA drop 11.6 "matches the frozen heads'" | — | 11.63 vs 12.80 / 13.15 | — | MINOR_DISTORTION (IL-MINOR-12) |
| E95 | LoRA val gain over hybrid +5.2 carried to test +6.3 | — | 69.50 − 64.33 = 5.17; 57.87 − 51.53 = 6.34 | test_compare.json; final_test.json | VERIFIED |

### §6 Limitations, Conclusion, Statements

| # | Claim | Paper | Record | Src | Verdict |
|---|---|---|---|---|---|
| E96 | Unseen test: 35 held out of prompts and labels, all 140 compete | — | 35 classes (4/7/24), seen-only train prompts, generalized val eval | FINDINGS steps 12, 18; summary.json | VERIFIED |
| E97 | Unseen mAP rose 1–2 epochs, then fell; A 11.0, hybrid 16.0, zero-shot 16.3; val, one split | — | u_A 11.0, u_hyb 16.0, floor 16.3; curves peak at ep 2 (A 19.5, hyb 18.9); seed 0 only | unseen_seed0_summary.txt; FINDINGS step 18 | VERIFIED (hybrid 16.0 vs 16.3 is "at" rather than clearly below zero-shot) |
| E98 | Test-time guide 6K–16K tokens; zero-shot +0.8 ns; trained heads −13 to −18 on val | — | +0.8 [−0.6, +2.3]; −13.5, −16.3, −17.7 (order 0) | FINDINGS step 21 | VERIFIED |
| E99 | Order agreement measured for zero-shot only; no one-order LoRA test; no inference memory on AK | — | consistent with logs (LoRA test run with 3 orders only) | FINDINGS steps 12, 30 | VERIFIED |
| E100 | Caching ≈11 GPU-h (§6) | — | 10.6 h (E23) | — | VERIFIED |
| E101 | ≈50 GPU-hours total (statements) | ~50 | cache 10.6 + zero-shot val study 2.2 (12:17–14:31) + heads ≈1 + unseen cache/heads 4.5 + guide cache 1.6 + gen AK 2.9 (val600 0.5, test 2.4) + MammalNet VJ 5.9, gen 2.5, speed 0.1 + LoRA ≈22.5 (smoke ≈0.5, init val 0.55, train 15.7, val 1.65, test 4.2) ≈ **53 h**; ≈48 h without the unseen and guide runs; MammalNet cutting (1.3 h) was CPU | cache.log, test_cache.log, gen.log, FINDINGS steps 12–30, B_r16/metrics.json | VERIFIED ("roughly 50"; excludes pre-protocol steps 1–11) |

(Rows E1–E101; E42 and E43 are protocol statements routed to the Methods table, leaving
99 Phase-E claim rows (grouped table cells count as one row): 90 VERIFIED, 9 MINOR_DISTORTION.)

---

## Methods fidelity (Mode 6) — §3–4 against code and logs

| # | Paper statement | Record | Match |
|---|---|---|---|
| M1 | Final decoder MLP and output head removed; last-layer state at `<|option_end|>` / `<|decide|>` | FINDINGS step 13 (last decoder layer attention-only; `CosineDecisionHead`) | ✓ |
| M2 | Two linear maps to 512-d, ℓ2-norm, score = 10·cos + b, one learned scalar bias | train_head.py l.116–117, l.140–142 (`log_scale` = log 10, not trained unless `--learn_scale`) | ✓ |
| M3 | All 140 official names as candidates, raw logits as scores | cache_feats.py l.27; FINDINGS step 11/13 | ✓ (period normalisation: IL-MINOR-13) |
| M4 | fps rule 8 if <10 s else 4, native resolution | cache_feats.py l.94; train_lora.py l.135; gen_baseline.py l.88 | ✓ rule; "chosen on validation" → IL-MEDIUM-2 |
| M5 | 3 random orders averaged at eval | final_test.py / step 24; test_cache.log "3 order(s)" | ✓ |
| M6 | Cache: h_d and 140 marker states, fp16, last layer | FINDINGS step 13 | ✓ |
| M7 | Train cached with 1 random order per clip; val/test with 3 | cache.log "1 order(s)", "3 order(s)" | ✓ |
| M8 | Head A: Eq.1, init VideoJev, BCE | A_bce_e40_lr1e-3 args: head jev, init vj, loss bce | ✓ |
| M9 | Linear: fixed 140-way on h_d, ASL | linear_asl_e40 args; ASL γ−=4, γ+=0, clip 0.05 (train_head.py l.154) | ✓ |
| M10 | Hybrid = s_jev + w_c·h_d + b_c; VJ init + zero per-class; starts at zero-shot | train_head.py l.119–131, l.144–145; FINDINGS step 16 (epoch-0 val 21.12) | ✓ |
| M11 | AdamW wd 0.01, batch 64, 5 % warm-up, cosine to 10 %, clip 1.0 | train_head.py l.31, l.40, l.178–181, l.195 | ✓ |
| M12 | Hybrid BCE 1e-3 80 ep; A BCE 1e-3 40 ep; linear ASL 3e-4 40 ep | runs/head/{c_ep80*, A_bce_e40_lr1e-3, linear_asl_e40}/metrics.json | ✓ (80 vs 160: IL-MINOR-11) |
| M13 | Best val per-class mAP checkpoint | train_head.py l.187–202 | ✓ |
| M14 | Higher wd and dropout lowered val mAP | step22.log: wd 0.1 62.94, wd 0.5 60.51, do 0.2 62.58, do 0.5 59.24 vs 63.47 (40 ep base) | ✓ |
| M15 | Seed covers head initialisation only | init deterministic; seed → mini-batch order | ✗ **IL-MEDIUM-1** |
| M16 | LoRA rank 16, α 32, dropout 0.05 | config.json rank 16, lora_dropout 0.05; train_lora.py l.77 `lora_alpha=2*rank` | ✓ |
| M17 | LoRA targets: attention (full + linear) and MLPs of LM | TARGETS l.76: q/k/v/o_proj, in_proj_qkv, in_proj_z, out_proj, gate/up/down_proj | ✓ |
| M18 | Continue hybrid head from seed 0 | config `head_init: runs/head/c_ep80/head.pt` (seed 0) | ✓ |
| M19 | Vision encoder frozen, runs live | train_lora.py l.147 (no_grad), step 30 | ✓ |
| M20 | 1 epoch, BCE, lr 1e-4 both parts, effective batch 16, fresh name order per clip | config epochs 1, lr_lora/lr_head 1e-4, accum 16; l.254 BCE; sha256 order per epoch | ✓ |
| M21 | Settings not tuned | single config B_r16 | ✓ |
| M22 | Generative: Qwen3.5-4B, thinking off, same frames, names in order 0, "Answer with the name…" | gen_baseline.py l.64–66, l.88–89; step 23 | ✓ |
| M23 | Score = summed log-prob of name; shared-prefix branching | gen_baseline.py; step 23 | ✓ |
| M24 | Val carved by iterative multi-label stratification, clip level, fixed seed | phase1_splits.py l.4–5, l.54 (Sechidis 2011, seed 0) | ✓ |
| M25 | Train 21,587, one corrupt skipped | summary.json; cache.log | ✓ |
| M26 | Test 6,096, 127 active | final_test.json | ✓ |
| M27 | MammalNet 695 / 3,841 availability subset | step 29 | ✓ |
| M28 | Metric definitions (per-class, segments, micro) | metrics.py | ✓ |
| M29 | Test labels opened once (frozen) + once (LoRA); diagnostics afterwards; all design choices on val | steps 7–11 used test labels for zero-shot exploration (fps) | ✗ **IL-MEDIUM-2** |
| M30 | Paired bootstrap over clips, 1,000 unless noted, classes without positives dropped | `get_map` drops empty classes; 300/200 resamples un-noted | partial → IL-MINOR-8 |
| M31 | Throughput: one RTX 6000 Ada, no other load, prepared frames → 140 scores | speed_vj.py l.1–2, l.28–35 (VideoJev idle); generative AK timings partly concurrent with final_test.py (≈1 % effect) | partial → IL-MINOR-7 |
| M32 | k-NN k = 10, standardised decide states, one order | gap_diag.py l.6, l.29 (`[:, 0]`), l.78 | ✓ |
| M33 | Domain probe: logistic regression, held-out AUC, 3 seeds | gap_diag.py l.94–112 | ✓ |
| M34 | Adversarial validation, one order | step 28; tv_eval.json | ✓ |
| M35 | Unseen protocol: per-class parts masked, epoch chosen on seen mAP | train_head.py l.42, l.104–108; step 18 | ✓ |
| M36 | MammalNet: top-1, mean class acc, 12-class mAP | mean class acc computed but not reported | partial → IL-MINOR-9 |
| M37 | Softmax pilot on 400 training clips | step 5 (ACE 139-name list) | partial → IL-MINOR-10 |
| M38 | Order-agreement study between "two random orders" | zs_val.py: canonical + one random | partial → IL-MINOR-1 |

## Internal consistency (C2)

- Same number everywhere: 51.5±0.2 (abstract, intro, Tab.1, §5.1, concl.), 57.9 / 77.7, 47.8, 35.1, 21.6, 30.6, +4.9,
  3.0M / 2.98M / 2.62M / 0.36M, 11 GPU-h, 1.8×, 1.07×, 11–13 points: identical across abstract, text, tables. ✓
- Table 1 ↔ Table 3 test column (21.6, 35.1, 47.8, 51.5, 57.9) ✓; Table 1 ↔ Table 2 one-order AK rows (15.0, 19.9,
  11.7, 17.9, 12.0, 17.0) ✓; §5.3 text ↔ Table 2 (+4.9, +5.0, 17.9 vs 11.7, −2.7, 1.07×) ✓.
- Differences computed from exact values: +3.7, +5.4, +6.3, +6.8, +5.2, 12.7, Table 3 drops ✓, except A drop 5.0
  (exact 4.94; IL-MINOR-4).
- Split / order / seed labelling: Table 1 marks one-order rows ¹ and the LoRA row ‡ ✓; Table 3 notes k-NN one order ✓;
  §5.1 one-order hybrid numbers lack "seed 0" (IL-MINOR-5); §5.2 ablation explicitly labelled validation ✓; §6
  negative results labelled validation ✓.
- Metrics paragraph promises MammalNet mean class accuracy that never appears (IL-MINOR-9).
- §5.4 "AUC ≈0.64" vs Table 3 range 0.62–0.65 (mean 0.63) (IL-MINOR-2).

## AI research failure-mode checklist (7 modes)

| Mode | Status | Evidence |
|---|---|---|
| 1 Implementation bug passing self-review | **CLEAR** | Every number has a saved log/JSON. Built-in equivalence checks pass: cache vs live logits max |Δ| 0.0000 on 200 clips per split (cache.log, test_cache.log); epoch-0 head reproduces zero-shot (0.2112) in every run; recomputed val mAP equals stored best_val for all 5 heads (`final_test.json` `val_sanity`); LoRA step-0 check |Δ| 0.0 and init val 58.58 = cached hybrid; branched vs full forward Δ ≤ 0.007; MammalNet logits identical between runs (720/720). Seeds give different, non-identical values (51.41/51.36/51.81); CIs differ across comparisons; no suspiciously round numbers. Crashes (corrupt video, OOMs) were logged, fixed and accounted for (21,586 + 1 skipped; 666 + 29 = 695). |
| 2 Hallucinated citation | **INSUFFICIENT EVIDENCE (out of scope here)** | Covered by the Stage 4.5 reference part. Only cross-check made here: literature numbers in Tables 1 match the authors' notes; the ARTEMIS micro-AP code claim rests on `integrity_report_stage2.5.md` IL-MINOR-1, not on FINDINGS. |
| 3 Hallucinated experimental result | **CLEAR** | 99/99 claim rows traced to records, 0 UNVERIFIABLE; "3 seeds" = 3 run dirs (c_ep80, _s1, _s2); "one seed" LoRA = one run dir (B_r16); 1,000 / 300 / 200 resample counts in JSON; GPU-hours and disk recomputed from timestamps and array shapes (10.6 h, 34.0 GB, ≈48–53 h). |
| 4 Shortcut reliance | **CLEAR** (with disclosed limits) | Controls exist for the main shortcut risks: k-NN with no learned parameters shows the same val→test drop (13.1); zero-shot shows none (−0.5); domain probe; adversarial val; species-seen analysis (gap_diag.json). Hybrid vs linear confound (loss/schedule/size) and the missing base-model / vision-only feature controls are stated in §5.1 and §6; the paper makes no claim that needs them. |
| 5 Bug reframed as insight | **CLEAR** | No "surprisingly/unexpectedly" framing (grep: none). The non-obvious findings were replicated or controlled: order sensitivity (2 orders, per-clip Spearman 0.78, consistent with cited prior work), val→test gap (k-NN, probe, adversarial split, 3 heads, 3 seeds), MammalNet reversal (presented as open, not as a mechanism), open-vocab failure (curves per epoch). |
| 6 Methodology fabrication | **SUSPECTED** | Two Methods/Protocol sentences do not match what ran: seed variation described as initialisation although initialisation is deterministic and the seed only changes mini-batch order (IL-MEDIUM-1); "test labels opened once / all design choices on validation" omits the pre-protocol zero-shot test evaluations of steps 7–11 from which the fps rule first came (IL-MEDIUM-2). All hyper-parameters, split sizes, frame rule, head definitions, losses and LoRA settings otherwise match code and logs (34/38 items ✓, 2 partial-minor). Not fabrication of experiments; a drift in the procedure description. Resolve by rewording, then CLEAR. |
| 7 Frame-lock | **CLEAR** | The record shows framing revised when evidence demanded it: ACE-playbook → candidate scoring; open-vocabulary headline dropped after step 18; "scoring beats generating" narrowed after MammalNet (step 29); SOTA comparison corrected after the micro-AP finding (step 19); test-like val tried and rejected (step 28). Title and abstract reflect the narrowed claims. |

Block condition: Mode 6 SUSPECTED → blocks until IL-MEDIUM-1 and IL-MEDIUM-2 are fixed (or overridden with reasoning).
Mode 2 INSUFFICIENT EVIDENCE here only because it belongs to the reference part.

## Tool Limitation Disclaimer
> This part verifies the authors' own numbers against their own experiment records and code; it cannot detect errors
> that are consistently present in both (e.g., a wrong label file used everywhere). The cache directories and model
> repositories were not part of the evidence copy, so cache disk size was recomputed from array shapes, and the
> VideoJev 2 fps default was checked against the authors' log only. Originality (Phase D) and reference checks (A/B)
> are out of scope for this part.

## Verification Audit Trail
1. Read the protocol (`integrity_verification_agent.md` Phase C, E, Mode 2, verdict criteria, output format) and
   `ai_research_failure_modes.md`.
2. Read `main.tex` in full (479 lines); extracted every number and factual statement about the authors' work.
3. Read FINDINGS.md in full (1,118 lines).
4. Loaded with `python -I`: final_test.json, speed_vj.json, mn_eval.json, mn_speed.json, gap_diag.json, tv_eval.json,
   B_r16/{test_compare,config,metrics}.json, runs/head/*/metrics.json args, phase1_zs_val/metrics.json,
   manifests/phase1/summary.json, ak_official_actions.json; recomputed means, sample sd (0.247), all differences from
   exact values, ratios (1.826, 1.072), AUC means (0.499, 0.634).
5. Read step16/17/22 logs and unseen_seed0_summary.txt; checked best-of-lr values for the §5.2 ablation.
6. Grepped scripts for hyper-parameters, initialisation, seeds, LoRA targets/alpha, prompt, fps rule, name formatting,
   metric definitions, k-NN/probe details, speed timing window.
7. Timing/GPU-hours from cache.log, test_cache.log, gen.log and FINDINGS timestamps; disk from cache array shapes.
8. Generative speed-contamination check: per-clip times in `gen_test/scores.jsonl`, linear fit on clips 200–6,096
   predicts 1.260 s for clips 5–200 vs 1.276 s measured.
9. No file in `ak_eval/` or `main.tex` was modified; only this report was written.
