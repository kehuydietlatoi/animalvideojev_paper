# Response to Reviewers — Revision 1 (2026-11-24)

Scope chosen by the author: **text-only revision** (no new experiments; the cached states and score files are on the
workstation). Items needing new analyses are marked DEFERRED and stated as limitations in the paper.
Status codes: DONE · PARTIAL · DEFERRED (stated as limitation) · DECLINED (with reason).

## Required revisions

| ID | Concern (sources) | Status | What changed (location) |
|---|---|---|---|
| RQ1 | Test-split "shift" vs leakage of sibling clips into the clip-level val split (DA C1 CRITICAL; R0 W2; R1 W1; R2 W1) | DONE (wording) / DEFERRED (near-duplicate analysis) | Claim rewritten in Abstract, contribution 2, §5.4 ("A random validation split overstates test performance"), Conclusion: both explanations stated, cause undetermined. §4 states that val is clip-level and may contain sibling clips. Added the existing nearest-train-neighbour evidence (median cosine 0.743 val vs 0.742 test, FINDINGS step 24) with its caveat. Per-segment drop added (tail ≈15 vs head ≈7). R2's point on AK's described per-class 80/20 split vs 127/140 test classes: NOT added — we could not verify the quoted split description in the AK paper text. |
| RQ2 | Gains not attributed to candidate scoring; "21 points above" vs 2022 CNNs (R0 W1; R1 W5; R2 W2; DA M1, M2) | DONE (reframing) / DEFERRED (control rows) | New title (no "candidate-scoring" credit). Abstract and contribution 1: most of the gain is the per-class linear readout (47.8); name score adds +3.6. §5.1: hybrid-vs-linear confounds (loss, schedule, size, score sum) stated; "complementary, not an isolated effect". 2022 baselines labelled as such in Abstract, C1, Table 1; MSQNet line marked "no per-class numbers available". §6: base-model and vision-only controls named as missing. |
| RQ3 | Overstated wording (R0 W3; R1; R2 W5; DA M3, M5) | DONE | MammalNet: "slightly worse" everywhere (Abstract, C3, §5.3, Conclusion). §4: availability subset (first 70 GB of the streamed archive), not random; VideoJev on all 695 (67.8) and on the 29 clips only it could process (65.5) reported. "Controlled protocol" removed from §2; §5.3 states it is VideoJev system vs base model (weights differ). §3.1 states VideoJev's LM was further trained. |
| RQ4 | Generative baseline and token-frequency argument (R1 W4; R2 W3; DA M4) | DONE (text) / DEFERRED (PMI / yes-no baseline) | Token-frequency explanation removed for per-class mAP; §5.3 now states per-class AP is invariant to per-name offsets, so the AK gap is within-behaviour ranking. MammalNet discrepancy left open with three candidate causes (label wording, single- vs multi-label vs single-answer prompt, clip length). §3.5 discloses: uncalibrated, single answer, one order, frames/prompt chosen for VideoJev; cites PMI calibration (Holtzman et al.). Claim limited to "against this uncalibrated baseline". |
| RQ5 | Cost and order reporting (R0 W3; R3 W1; DA M6, m1) | DONE | §3.3: caching ≈11 GPU-hours, 34 GB. §5.3: three-order averaging ≈2–2.5 s/clip removes the speed advantage; 1.8× stated "with one name order" (Abstract, C3). §5.1: one-order hybrid 47.6 / 68.4 and linear 45.0 / 63.8 (FINDINGS step 28). §6 "Scope and cost": "cheap" refers to training. Statements: ≈50 GPU-hours total. Minimum inference memory: not reported (not measured for AK inference). |
| RQ6 | Literature (R0 W4; R2 W4; DA) | DONE | Added and verified: EthoCLIP (CVPR 2026, full author list), VideoICL, Zhang et al. NeurIPS 2024, Gupta et al. ECCV 2024, Perrett et al. CVPR 2023, Zheng et al. ICLR 2024, Holtzman et al. 2021, Beery et al. ECCV 2018. "Could not access" wording removed; EthoCLIP described as having no result on the official AK action split that we found. Novelty sentence narrowed to training heads/adapters for multi-label recognition over the full AK label set. R2's claim that VideoICL evaluates on AK: not stated in the paper (VideoICL abstract does not mention AK; unverified). |
| RQ7 | §5.2 val/test mixing; A control; LoRA confounds; order claim val-only (R0; R1 W3; R2; DA M7, m3, m4) | DONE | §5.2: validation numbers labelled, 40.6 identified as the random-init A control, note that val overstates per-class methods. §5.1: LoRA differences from the frozen recipe listed, single seed, untuned (§3.4); order-robustness claim marked validation-only. §4: seed variation covers head init only. |
| RQ8 | Printing `\todo`, bib year, CVPR kit (R0; R2) | DONE / PENDING kit | `\todo` macro prints only in camera-ready mode; AnimalMotionCLIP key → `zhong2025animalmotionclip`. CVPR kit + bib style: at Stage 5. |

## Suggested revisions

| ID | Concern (sources) | Status | Note |
|---|---|---|---|
| S1 | Figure: method layout / per-behaviour gain by category and taxon (R0 W5; R2; R3 W4) | DEFERRED | Per-behaviour figure needs saved score arrays (workstation). Stated in §6 as not done. Method figure: possible at Stage 5 once LaTeX compiles. |
| S2 | Control rows: base Qwen3.5-4B states, pooled vision features (R0 W1; R2 W2; DA) | DEFERRED | Stated in §6 and Conclusion as next step. |
| S3 | Order agreement / κ framed as reliability (R3 W2) | PARTIAL | §3.2 frames the 49.6% agreement as annotator unreliability, cites Zheng et al.; §6 states agreement measured for zero-shot only. |
| S4 | Link to camera-trap domain shift; field footage (R3 W3) | DONE | §5.4 last sentence (Beery et al.); Conclusion names field footage as next step. Probe attributes (taxon, length, resolution): DEFERRED. |
| S5 | Ethics / provenance / intended use / energy (R3 W6) | DONE | Statements: no video redistributed, intended use with human review, ≈50 GPU-hours. |
| S6 | Replication details, bootstrap handling (R1) | DONE | §4: bootstrap drops classes without positives; seeds cover head init; code, manifests, prompts and order seeds released. §3.2: native resolution. |
| S7 | MSQNet per-class; matched-recipe linear/MLP; random-init hybrid; multi-order cached hybrid control for LoRA (DA M1; R1 W3, W5) | DEFERRED | Named as limitations (§6 first paragraph). |
| S8 | Operating points / calibration (R3 W5) | DEFERRED | §6: "We report ranking metrics only, not operating points or calibration." |

## Other individual points

| Point (source) | Status |
|---|---|
| Pretraining contamination (DA m2) | DONE — §5.1 parenthetical caveat |
| Segment means over 127 active classes (DA m5) | DONE — §4 Metrics |
| Basis for "official" per-class metric (R2) | DONE — §4/§5.4: released evaluation code averages per-class AP (AK README → SlowFast `get_map`) |
| Softmax pilot uncertainty (DA m6) | DECLINED — kept as a pilot, labelled "400 training clips"; it does not affect any reported comparison |
| Probe order / k-NN single order (DA m7, m8; R1 W2) | PARTIAL — Table 3 caption states k-NN uses one order and the probe is held-out; prevalence/selection-bias analysis DEFERRED |
| "Per-class bias" ablation for A (R2) | DEFERRED |
| Hybrid ≈ label-query models (R2) | DONE — one sentence in §3.3 |
| LoRA row bold-faced (R2) | DONE — bold removed, marked ‡ (one seed, second test look) |

## Disagreements with reviewers
None declined on substance. The one DECLINED item (softmax pilot) is minor and explained above.

---

# Round 2 — response to the verification re-review (R5_EIC_rereview.md), 2026-11-24

| ID | Issue | Status | Change |
|---|---|---|---|
| RQ5 (residual) | GPU memory, 1-order LoRA, "adapted cheaply" | DONE / DEFERRED | Abstract reworded ("when only small parts of it are trained", "head trained in minutes"). Inference memory and 1-order LoRA test numbers were never measured: now stated in §6. |
| RQ8 (residual) | CVPR kit, page limit | PENDING | Stage 5 (format conversion). |
| NEW-1 | Calibration cannot change per-class mAP | DONE | §3.5: content-free calibration subtracts a per-name prior → affects micro-AP/top-1 only; per-name yes/no or multi-label prompts could change per-class mAP. §6 and Conclusion updated accordingly. |
| NEW-2 | Median NN cosine cannot exclude minority leakage | DONE | §5.4 sentence weakened ("not closer on typical cases; does not exclude overlap for a minority of clips"). Upper-tail statistic: DEFERRED (needs cached states). |
| NEW-3 | k-NN grouped with per-class-parameter methods | DONE | Abstract: "for per-class heads and k-nearest neighbours". |
| NEW-4 | Conclusion credits "candidate scorer" | DONE | "VideoJev beats its generative base model". |
| NEW-5 | "Different scale" covers AnimalMotionCLIP | DONE | §2: MSQNet and ARTEMIS micro-averaged; AnimalMotionCLIP unstated. |
| NEW-6 | Seed-0 paired vs mean differences | DONE | §5.1: hybrid − linear +3.7 mean (+3.6 seed-0 paired); LoRA +6.3 / +6.8 vs 3-seed mean, seed-0 paired CIs labelled; §5.4 +6.3. |
| NEW-7 | Length normalisation is a rescaling | DONE | §3.5 "shifting or rescaling ... by a per-name amount". |
| NEW-8 | Abstract length | DONE | 222 → ~185 words. Page count: Stage 5. |
| NEW-9 | Per-segment val numbers missing | DONE | §5.4 gives validation head/tail ranges across seeds next to test. |
