# Editorial Decision — Round 1 (2026-11-24)

**Manuscript**: Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition
**Venue (simulated)**: CVPR-style 8-page double-blind workshop, computer vision for animals

## Decision: **Minor Revision** (with one Devil's-Advocate CRITICAL that must be resolved; Accept is excluded)

## Reviewer summary
| Reviewer | Role | Recommendation | Score | Confidence |
|---|---|---|---|---|
| EIC | workshop program chair | Minor (accept-leaning once W1–W3 fixed) | 69 | 4 |
| R1 | ML evaluation methodology | Minor | 72 | 4 |
| R2 | animal action recognition / video LLMs | Minor | 66 | 4 |
| R3 | behavioural ecologist | Minor | 74 | 3 |
| DA | devil's advocate | 1 CRITICAL, 7 MAJOR, 8 MINOR | — | — |

Mean score 70.3. Report files: `R0_EIC.md`, `R1_methodology.md`, `R2_domain.md`, `R3_perspective.md`, `R4_devils_advocate.md`.

## Consensus analysis

**Strengths all five agree on**: careful test-set protocol (labels opened once, extra LoRA look disclosed), paired bootstrap,
cache-exactness checks, honest negative results; the per-class vs micro-AP finding, backed by released code, is the
most robust and reusable contribution (R0, R1 S-list, R2 S1, R3, DA observations).

**[CONSENSUS-4] Val→test gap: "official test split is shifted" vs. leakage of sibling clips into the clip-level
validation split** — R0 W2, R1 W1, R2 W1, DA C1 (CRITICAL). R3 (W3) does not dispute; reads the gap as a deployment
warning. All four ask for (a) a near-duplicate / nearest-train-neighbour analysis on the cached states or a grouped
split, or (b) rewording to "a random clip-level validation split overestimates test by 11–13 points; cause
(shift or source-video overlap) undetermined". R2 adds: AK paper describes a clip-level per-class 80/20 split, yet only
127/140 classes have test positives — mention it.

**[CONSENSUS-4] Trained gains are not attributed to candidate scoring** — R0 W1 ("critical for framing"), R1 W5,
R2 W2, DA M2. Linear alone gives 47.8 of 51.5; hybrid vs linear differs in loss/epochs/LR/capacity/inputs and is a
score-level ensemble. Requested controls: heads on base Qwen3.5-4B states; linear on pooled vision-encoder features;
linear with matched BCE/80 ep/LR; ~3M MLP; hybrid with random-init Jev part; linear + frozen zero-shot late fusion.
Minimum: retitle/reframe so "candidate scoring" is claimed only zero-shot and as the +3.6 component.

**[CONSENSUS-4] Overstated wording** — R0 W3, R1 (conclusion), R2 W5/Conclusion, DA M5: MammalNet "tied" / "at least as
accurate" contradict −2.7 [−5.3, 0.0]; "random 18% subset" is an availability sample; 29 long clips dropped.

**[CONSENSUS-4] "Cheap" omits caching and inference cost** — R0 W3c, R2 (title), R3 W1, DA m1. Report caching GPU-hours,
inference s/clip incl. 3 orders, GPU memory; scope "cheap" to head training.

**[CONSENSUS-3] Generative baseline and its explanation** — R1 W4, R2 W3, DA M4 (+ DA M3). The token-frequency argument
cannot explain a per-class AP gap (class-level offsets cancel, as the paper's own sum-vs-mean result shows); baseline
asks for a single answer and is uncalibrated; one order vs three. Requested: PMI / content-free calibration and/or
per-name yes/no likelihood; same order count for both; DA M3: say the comparison is "VideoJev system vs its base
model", not readout vs readout (VideoJev's LM was further trained).

**[CONSENSUS-3] Literature positioning** — R0 W4, R2 W2/W4, DA M1: "21 points above" compares with 2022 CNNs; no
per-class number for the MSQNet line (code public); cite EthoCLIP properly; R2 lists verified missing refs (VideoICL
arXiv 2412.02186 — narrows the novelty sentence; Zhang et al. NeurIPS 2024; Gupta et al. ECCV 2024; Perrett et al.
CVPR 2023; Zheng et al. ICLR 2024; Holtzman et al. EMNLP 2021).

**[CONSENSUS-3] Single forward pass vs three-order averaging** — R0 W3b, DA M6, R3 W2: headline numbers use 3 passes
(~2.1 s/clip, slower than generative 1.28 s); report 1-order numbers and matched-order latency; R3 frames order
sensitivity as observer reliability (report agreement/κ for zero-shot, hybrid, LoRA).

**[CONSENSUS-4] No figure; no per-behaviour / per-taxon view for the animal audience** — R0 W5, R2 (Discussion),
R3 W4, DA stakeholders.

**Corroborated (2 reviewers)**: LoRA gain confounded with per-epoch order augmentation, LR, schedule; order-sensitivity
reduction shown on val only (R1 W3, DA m3/m4). Sec. 5.2 val numbers mixed with test numbers and selected on the
inflated val split (R0 minor: "40.1 in Tab. 3 vs 40.6 in text"; R2 minor; DA M7). AnimalMotionCLIP year/key mismatch
(R0, R2). Remaining `\todo` prints in the PDF (R0).

**Single-reviewer items**: R3 W3 (link to camera-trap domain shift literature, PanAf20K as next step), W5 (operating
points), W6 (ethics/provenance/energy); R1 W2 (selection bias, class-prevalence, probe details), bootstrap with
absent-positive resamples, replication details (prompt text, resolution, checkpoint, order seeds); R2 per-class bias
ablation for A, per-segment val→test drop, basis for calling per-class mAP "official".

## Points of disagreement
1. **Severity of the val→test claim**: DA CRITICAL vs R0/R1/R2 Major vs R3 accepts it as shift. *Resolution*: treated
   as a required item with DA-CRITICAL status; resolved either by the near-duplicate analysis (if it shows no val
   near-duplicate mass, the shift reading can stay, hedged) or by rewording to "cause undetermined". Conservative
   principle: the claim cannot stay as written.
2. **Attribution controls: experiment vs reframing**: R0 "experiment strongly recommended", R2 "at least one row", DA
   "otherwise retitle". *Resolution*: reframing is required; one control row (base Qwen3.5-4B states or vision-only
   probe) is strongly recommended but not required for a workshop.

## DA-CRITICAL disposition
- **C1 (val leakage vs test shift)**: not resolved in the current draft → Required R1 below. Accept impossible until
  resolved.

## Decision rationale
All four reviewers recommend Minor Revision for a workshop and agree the execution is careful and the metric finding is
valuable. The problems are in interpretation: one central claim (test-split shift) has an equally good rival
explanation that the data cannot rule out (DA CRITICAL, raised independently by three reviewers), the title credits a
mechanism the trained results do not isolate, and several sentences round results in the paper's favour. These are
fixable by rewording plus, ideally, one or two cheap analyses on the existing cache, which is why the decision is Minor
rather than Major. Accept is excluded by the DA CRITICAL.

## Required revisions (must fix)
| # | Item | Source | Severity | Section | Effort |
|---|---|---|---|---|---|
| RQ1 | Resolve shift-vs-leakage: near-duplicate / nearest-train-neighbour analysis on cached states (val vs test), or reword everywhere to "cause undetermined"; note AK's described split vs 127/140 | DA C1, R0 W2, R1 W1, R2 W1 | CRITICAL | Abstract, C3, §5.4, Tab. 3, Concl. | text 1 h; analysis ~½ day (workstation) |
| RQ2 | Reframe attribution: title/abstract/C1 no longer credit candidate scoring for trained gains; state hybrid-vs-linear confounds; qualify "21 points above" as vs 2022 baselines | R0 W1, R1 W5, R2 W2, DA M2, M1 | Major | Title, Abstract, §1, §5.1–5.2 | text 1–2 h (+ optional control row) |
| RQ3 | Correct overstated wording: MammalNet result, "random" subset (→ availability subset, report 695 vs 666), "controlled" → VideoJev system vs base model | R0 W3, R2 W5, DA M3, M5 | Major | Abstract, C2, §2, §4, §5.3, §6, Concl. | 1 h |
| RQ4 | Fix the generative-baseline argument: token-frequency explanation limited to micro-AP/top-1; disclose single-answer prompt, tuning for VideoJev, one order; (optional: PMI-calibrated variant) | R1 W4, R2 W3, DA M4 | Major | §1, §3.5, §5.3 | text 1 h; PMI run ~1 day |
| RQ5 | Cost and order reporting: caching GPU-hours, inference cost with 3 orders, GPU memory; 1-order numbers for main rows; scope "cheap" and "single forward pass"/"1.8×" to 1-order | R0 W3, R3 W1, DA M6, m1 | Major | Title/Abstract, §3.2–3.3, §5.1, §5.3 | text 1 h (numbers mostly in logs) |
| RQ6 | Literature: cite EthoCLIP correctly, VideoICL (narrow novelty sentence), order-bias and VLM-as-classifier refs; drop "could not access" wording | R0 W4, R2 W4 | Major/Minor | §2, §6 | 1–2 h + verification |
| RQ7 | Mark §5.2 numbers as validation and name the A control (40.6 = random-init); flag val inflation; LoRA order-sensitivity claim marked val-only; LoRA confounds stated | R0, R1 W3, R2, DA M7, m4 | Minor | §5.1–5.2 | 30 min |
| RQ8 | Remove printing `\todo`s; AnimalMotionCLIP year; CVPR kit | R0, R2 | Minor | statements, bib | 30 min |

## Suggested revisions (should fix)
| # | Item | Source | Priority |
|---|---|---|---|
| S1 | One figure: method layout and/or per-behaviour AP gain by category/taxon, 5 best/worst | R0 W5, R2, R3 W4 | P1 |
| S2 | Control row: heads on base Qwen3.5-4B states, or linear on pooled vision features | R0 W1, R2 W2, DA | P1 (workstation) |
| S3 | Order agreement (κ) for zero-shot / hybrid / LoRA, framed as reliability | R3 W2 | P2 |
| S4 | Link val→test gap to camera-trap domain shift; next step on field footage | R3 W3 | P2 |
| S5 | Ethics/provenance/intended use/energy sentences | R3 W6 | P2 |
| S6 | Replication details (prompt text, resolution, order seeds), bootstrap handling | R1 | P2 |
| S7 | MSQNet per-class re-evaluation; matched-recipe linear / MLP / random-init hybrid; multi-order cached hybrid control for LoRA | DA M1, R1 W3, W5 | P3 (experiments) |
| S8 | Operating points (precision at fixed recall) | R3 W5 | P3 |

## Revision roadmap
- **P1 text (can be done now, no GPU)**: RQ2, RQ3, RQ4 (text), RQ5 (from logs), RQ6, RQ7, RQ8, S3–S6 text parts; RQ1 reworded.
- **P1 analysis (workstation, cached states)**: RQ1 near-duplicate analysis; S1 per-behaviour figure (from saved scores); S2 one control row.
- **P3 optional experiments**: PMI baseline, MSQNet per-class, confound controls.
