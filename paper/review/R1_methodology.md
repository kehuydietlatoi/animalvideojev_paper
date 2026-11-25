# Peer Review Report

## Manuscript Information
- **Title**: Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition
- **Manuscript ID**: Anonymous workshop submission (CVPR-style workshop on computer vision for animals)
- **Review Date**: 2026-11-24
- **Review Round**: Round 1

---

## Reviewer Information

### Reviewer Role
Peer Reviewer 1 (Methodology)

### Reviewer Identity
Machine-learning evaluation researcher: test-set hygiene, model selection on validation, bootstrap and statistical testing, seeds and variance, baselines and fair comparisons, reproducibility.

### Review Focus
Whether the experimental protocol supports the three claims: (1) the frozen-backbone hybrid head and LoRA results, (2) scorer beats generation zero-shot under a controlled protocol, (3) the two evaluation pitfalls, especially the "test split is shifted" diagnosis. I check comparison fairness, selection on validation versus test, variance reporting, and alternative explanations.

---

## Overall Assessment

### Recommendation
- [x] **Minor Revision** (workshop calibration; several issues would be Major at a main-conference venue)

**Overall score: 72 / 100**

### Confidence Score
4. The evaluation methodology is squarely in my area; I am less familiar with VideoJev internals.

### Summary Assessment
The paper adapts VideoJev-4B, a video LLM with a candidate-scoring readout, to Animal Kingdom multi-label behaviour recognition. It reports (i) a 3M-parameter hybrid head on cached frozen states reaching 51.5 ± 0.2 per-class mAP and 57.9 with LoRA, (ii) a zero-shot comparison against log-likelihood scoring by the same backbone (+4.9 per-class mAP on Animal Kingdom, tie on MammalNet), and (iii) two evaluation pitfalls (per-class vs micro AP; validation-to-test drop). Methodologically, this is above average for a workshop paper: design choices are said to be made on validation, test looks are counted, paired bootstrap CIs are given, seeds are reported for the main row, and negative results and attribution limits are stated openly (Sec. 6). The main weaknesses are in the inference drawn from the evidence rather than in the numbers themselves. The "official test split is shifted" conclusion has an equally plausible alternative, near-duplicate leakage between training and the randomly carved validation split, which the presented evidence cannot distinguish. The LoRA gain confounds backbone adaptation with name-order augmentation and extra training. The generative baseline uses a single-answer prompt that is arguably not the strongest likelihood baseline for a multi-label task, and the token-frequency explanation offered for its weakness does not apply to per-class AP. Capacity and loss are not matched in the hybrid-versus-linear comparison. None of these invalidates the paper; most are fixable by rewording plus one or two cheap analyses on the existing cache. I recommend Minor Revision.

---

## Strengths

### S1: Clean test-set hygiene, stated explicitly
Sec. 4 "Protocol": all choices made on a stratified validation split carved from the official training split; the test labels were opened "once for the frozen recipes ... and once more for LoRA, which we report as an additional look." This level of disclosure is rare and makes the main numbers credible. Hyperparameters (LR, loss, epochs) per head are listed (Sec. 3.3).

### S2: Controlled zero-shot comparison with a strong engineering check
Sec. 3.5 and Tab. 2: same frames, prompt, and name order for both models; the shared-prefix KV/recurrent-state branching is validated against full forward passes (difference ≤ 0.007), and the cache is validated against live logits (|Δ| = 0 on 200 clips, Sec. 3.3). The authors also correctly note that summed vs length-normalised log-probabilities give identical per-class rankings. Paired bootstrap CIs are reported for the deltas, and the MammalNet result, which goes against the headline, is reported rather than omitted.

### S3: Variance and paired uncertainty on the key comparisons
The hybrid is run over 3 seeds (51.5 ± 0.2); hybrid vs linear (+3.6 [+2.1, +5.0]) and LoRA vs its own seed-0 starting head (+6.5 [+4.8, +8.3]) use paired bootstrap intervals. Comparing LoRA to the exact checkpoint it started from is the right pairing.

### S4: Name-order sensitivity is measured and handled
Sec. 3.2 quantifies a positional bias (top-1 agreement 49.6% across two orders; top-1 in first 20 names on 33–37% vs 14% expected), and the method averages three orders at evaluation. Tab. 1 marks one-order vs three-order rows. This is an important and often ignored confound for list-based LLM scoring.

### S5: Useful metric-hygiene finding with direct evidence
Sec. 5.4 ties the "mAP" of MSQNet/ARTEMIS to `average='micro'` in released code, and Tab. 1 shows the same model at 35.1 per-class vs 66.2 micro. Head A and Linear having near-identical micro-AP (66.2 vs 65.5) but 12.7 points apart per class is a convincing demonstration.

---

## Weaknesses

### W1: "The official test split is shifted" is not distinguished from leakage into the random validation split
**Problem**: Sec. 5.4 and Tab. 3 attribute the 11–13 point val→test drop to the test split coming "from a different distribution." The evidence (k-NN drops 54.0 → 40.9; domain probe AUC ≈ 0.50 for val vs ≈ 0.64 for test) is equally consistent with the opposite story: Animal Kingdom clips are cut from longer source videos, the paper notes that no source-video IDs are released, so a random multi-label-stratified carve almost certainly puts clips from the same source video (same animal, scene, camera) into both training and validation. That inflates validation for any method that memorises instance-specific features (per-class heads, k-NN) and leaves zero-shot unaffected, which is exactly the pattern in Tab. 3. A probe that cannot separate val from train is also what leakage predicts. Under this reading, the test split is the *clean* one and the validation split is optimistic, which is a different and arguably more actionable conclusion.
**Why it matters**: This is one of three headline contributions and it appears in the abstract and conclusion ("the official test split is shifted from the training split"). The causal language is not supported by the current analyses.
**Suggestion**: (a) Using the cached `<|decide|>` states, compare the distribution of nearest-train-neighbour cosine similarity for val clips vs test clips. A heavy high-similarity mode for val (near-duplicates) points to leakage; similar distributions point to genuine shift. (b) Re-run k-NN and the hybrid on validation after removing val clips whose nearest training neighbour exceeds a similarity threshold, or after a cluster-grouped split (cluster states or frame hashes as proxy video IDs, then split by cluster). If the val–test gap closes, the issue is leakage. (c) Until then, reword the abstract, Sec. 5.4 and the conclusion to "a randomly carved validation split overestimates test performance by 11–13 points; this is consistent with test-split shift or with source-video leakage into a random validation split, which we cannot separate without video IDs." The practical recommendation (do not read absolute numbers from a random val split) survives either way.
**Severity**: Major

### W2: Other contributors to the val–test gap are not controlled
**Problem**: (i) For trained heads, the checkpoint "with the best validation per-class mAP is kept" (Sec. 3.3) over up to 80 epochs, and LR/loss/epochs were tuned on the same split, so the validation numbers in Tab. 3 carry selection bias that zero-shot does not. (ii) Per-class AP depends on per-class prevalence and positive counts; the stratified val split has matched label marginals by construction, while test has 127 active behaviours and possibly different prevalence. (iii) The domain probe's AUC of 0.62–0.65 could reflect label-prior shift (different behaviour mix) rather than covariate shift, since `<|decide|>` states encode behaviour content. The probe protocol (held-out evaluation? class balancing between 21K train and 6K test?) is not described.
**Why it matters**: Each mechanism inflates the "drop" independently of any distribution shift; the k-NN row mitigates (i) but not (ii)–(iii).
**Suggestion**: Report val numbers for the trained heads from a second, untouched validation fold (or nested split) to remove selection bias; report the per-class prevalence comparison (e.g. KL or a scatter of val vs test positive rates) and recompute the val–test drop on the same 127 classes; run the domain probe with label-conditional reweighting (or within frequent behaviours separately) and state that the AUC is measured on held-out folds with balanced classes.
**Severity**: Minor to Major (depends on how W1 is addressed)

### W3: The LoRA gain confounds backbone adaptation with order augmentation and extra training
**Problem**: Sec. 3.4: LoRA "continue[s] training the hybrid head from seed 0" for one more epoch with "a fresh random name order per clip," at LR 1e-4 and effective batch 16. The frozen heads were trained on a cache with a single fixed random order per training clip (Sec. 3.3). The +6.5 gain (Sec. 5.1) and the reduced order sensitivity (5.7 vs 1.5 validation points from order averaging) are attributed to adapting the backbone, but order augmentation alone, or simply more head training at a different LR/batch, could explain part of both. The LoRA hyperparameters (rank 16, α 32, LR 1e-4, one epoch) are also not stated to be chosen on validation, and it is a single seed.
**Why it matters**: The claim "Adding LoRA to the language model reaches 57.9" is fine as a measurement, but "LoRA training also made the model much less sensitive to name order" and the +6.5 attribution are causal claims.
**Suggestion**: Cheap control: cache 3–5 random orders per training clip (the frozen backbone makes this a one-time cost) and train the hybrid head with per-epoch order sampling; report its test/val score and order sensitivity next to LoRA. Also state how LoRA hyperparameters were chosen; if not tuned, say so. Rephrase the order-sensitivity sentence as an observation unless the control is run.
**Severity**: Major (for the attribution); Minor if reworded

### W4: Generative baseline strength and the explanation of its weakness
**Problem**: (i) The generative model is asked to "answer with a name from the list" (Sec. 3.5), i.e. a single-answer prompt, and scored by P(name as answer). For multi-label recognition, the established likelihood baseline is per-candidate binary querying (e.g. P("Yes") to "Is the animal [behaviour]?"), which avoids competition among co-occurring labels. The authors' own pilot shows softmax competition hurts the scorer (26.0 vs 28.9, Sec. 3.2); the single-answer generative prompt imposes the same competition on the baseline. (ii) The frame rate (8/4 fps) and prompt were tuned on validation for VideoJev, then reused for the baseline. (iii) Sec. 5.3 and the intro explain the Animal Kingdom gap by names "whose likelihood is dominated by token frequency." Per-class AP ranks clips *within* a class; a per-class additive bias from token frequency cancels out, so this mechanism cannot explain a per-class mAP gap (it could explain the micro-AP gap). (iv) The comparison is reported for one name order only, so the CI excludes order variance, which Sec. 3.2 shows is large.
**Why it matters**: Contribution 2 is framed as "scoring vs generating under a controlled protocol." With a possibly weak generative scoring rule and hyperparameters tuned for one side, the +4.9 is an upper bound on the architectural advantage.
**Suggestion**: Add a per-candidate yes/no likelihood baseline (140 short branches from the shared prefix, same machinery already implemented), or at minimum discuss why it was not used. Report both models averaged over the same three orders (or show the delta per order). Correct the token-frequency explanation to apply only to micro-AP, or replace it with an explanation consistent with per-class ranking (e.g. clip-dependent interaction between prompt competition and label co-occurrence). Note that frames/prompt were chosen for VideoJev.
**Severity**: Major for the claim as phrased; Minor if the claim is narrowed to "this generative scoring rule"

### W5: Hybrid vs linear conflates the name-based score with capacity and loss
**Problem**: Sec. 5.1 concludes from +3.6 per-class mAP that "the name-based VideoJev score adds information on top of a per-class classifier on the same state." But the hybrid has 2.98M parameters vs 0.36M, uses BCE vs ASL, LR 1e-3/80 epochs vs 3e-4/40 epochs, and starts from a pretrained zero-shot scorer, and it also reads the 140 marker states h_c (extra inputs), not only h_d. The linear head is evaluated with one seed (no ±).
**Why it matters**: The "adds information" conclusion requires ruling out capacity, loss, and optimisation budget.
**Suggestion**: Add (a) an MLP head on h_d with roughly 3M parameters, trained with the same loss/schedule as the hybrid, and (b) the hybrid with the VideoJev part randomly initialised (tests whether the pretrained scorer, not just the extra marker-state input, matters). Report linear and A over 3 seeds, and state the size of the validation search for each head so tuning budgets are comparable.
**Severity**: Minor

---

## Detailed Comments

### Title & Abstract
- The abstract states as fact that "the official test split is shifted from the training split"; see W1. Suggest the hedged wording proposed there.
- "outperforms its own generative backbone ... scored by answer log-likelihood": adding "single-answer" would make the scope precise (W4).

### Introduction
- Line ~61: "favours names made of common tokens" as a drawback of likelihood scoring is true for cross-class ranking (micro-AP, top-1) but not for per-class AP (W4-iii).
- Contribution 1 compares 51.5 to 30.6 of X3D+EQL; the comparison spans a Kinetics-scale backbone vs a 4B video LLM pretrained on far more data. The text in Sec. 5.1 already says "We do not claim state of the art" for micro-AP; the same caveat should apply to the per-class comparison in the contribution list.

### Methodology / Research Design
- Sec. 3.2: The softmax-vs-logits pilot uses 400 *training* clips; fine for a pilot, but say whether these clips were later in the training set of the heads (no leakage issue for test, but clarity).
- Sec. 3.2: "on our validation split we chose 8 fps ..." — give the candidate grid and validation scores (one line or supplementary).
- Sec. 3.3: Training clips are cached with one order, val/test with three. Evaluating with three-order averaging while training on one fixed order per clip is a train/test mismatch worth noting; it also bears on W3.
- Sec. 3.3: "checkpoint with the best validation per-class mAP is kept" — with 80 epochs and per-epoch selection, report how many checkpoints were compared and whether the chosen epoch is stable across seeds.
- Sec. 3.4: one epoch, single seed, validation still rising. Acceptable for a workshop if labelled as a lower bound, which the paper mostly does.
- Possible pretraining contamination: VideoJev's training data "include no animal-behaviour dataset," but Animal Kingdom clips are sourced from public online video; large video-LLM pretraining corpora may contain the same source videos. "Never saw Animal Kingdom data" (Sec. 5.1) should be softened to "was not trained on Animal Kingdom annotations."

### Sampling / Data
- Sec. 4 "Data": the MammalNet subset is "random" but "determined by which source videos we downloaded." Download availability is not random (dead links correlate with upload age, region, channel). Call it a convenience subset, report its class distribution vs the full test split, and note that 29 of the longest clips were dropped from the paired comparison (695 → 666), which conditions the comparison on clip length, the very variable driving the speed result.
- Head/middle/tail counts (17/29/94 = 140) are over all behaviours, but only 127 have test positives. State the per-segment number of active classes used in the averages and whether the dataset-paper baselines in Tab. 1 averaged over the same 127 classes; otherwise the literature rows may not be strictly comparable.

### Analysis Methods / Statistics
- Bootstrap for per-class mAP: with tail classes having very few test positives, some resamples will contain zero positives for some classes. State how those are handled (drop class from that resample's mean, or stratify the bootstrap by class). This affects interval widths for the tail.
- The bootstrap intervals capture test-sampling variance only. For single-seed rows (Linear, A, LoRA) the training-seed variance is absent; for the hybrid the seed SD (0.2) is small, which is reassuring, but the LoRA single seed is a different regime (stochastic order sampling, 16 h of training). Say so in the caption of Tab. 1 (it partly does: "one seed, one epoch").
- The MammalNet top-1 CI [−5.3, 0.0] is reported as "touching zero"; given 1,000 resamples, report the bootstrap p-value or use 10,000 resamples for this borderline interval.
- Number of tests is small; no multiple-comparison correction is needed, but avoid "significant" language for the +0.8 context result unless an interval is shown (Sec. 6).
- Tab. 3 domain probe: describe train/eval split of the probe, class balancing, and regularisation; report a CI rather than a range of three seeds.

### Results / Findings
- Sec. 5.2 ablations are on validation, single seed, with differences of 0.0–0.1 interpreted as "changed nothing"; fine, but add the seed SD of the validation metric (from the hybrid's 3 seeds) so readers can judge which differences are real (e.g. 44.2 vs 40.6).
- Tab. 3 lists k-NN with one order while other rows use three; since order averaging adds ~5.7 val points to the frozen hybrid (Sec. 5.1), say whether order affects the k-NN drop.
- The adversarial-validation experiment (Sec. 5.4) "lowered test accuracy, so we did not adopt it." This means a candidate recipe was evaluated on test and rejected based on test performance, and k-NN was also evaluated on test. These are additional test looks not covered by the Sec. 4 statement ("opened once ... once more for LoRA"). They do not inflate the reported numbers (the rejected option was worse), but the protocol statement should list all test looks. Also, the decision not to adopt should be justified by validation evidence, not test.
- Results that contradict the headline (MammalNet, open vocabulary, test-time context) are reported; no sign of selective reporting.

### Discussion / Limitations
- Sec. 6 is honest and well scoped. Two additions: the backbone control (heads on Qwen3.5-4B states) is cheap given the existing caching pipeline and would directly address what the paper calls the key attribution gap; even a linear head on Qwen3.5-4B last-token states would help. Also list the W3 order-augmentation confound.

### Conclusion
- "Zero-shot it is at least as accurate as its own generative backbone": on MammalNet the point estimates favour the generative model on both metrics (top-1 interval [−5.3, 0.0]). "Not significantly worse on MammalNet and better on Animal Kingdom" is the accurate statement.
- "Do not read absolute numbers from a validation split carved from training data" is supported; the reason (shift vs leakage) is not (W1).

### Reproducibility
- Good: split manifests, evaluation code, per-run results and MammalNet clip list promised in the supplement; hyperparameters for heads and LoRA listed; hardware stated.
- Missing for replication: the exact prompt/instruction text for both models, frame resolution / max visual tokens, the VideoJev-4B checkpoint identifier/revision, the iterative-stratification library and seed, k for k-NN chosen how, and the random seeds for name orders. Add these to the supplement and reference them in Sec. 3–4.
- Cached features: state whether the cache files or the code to regenerate them will be released, since every head result depends on them.

### Methodological Fallacies Detected
- **Alternative explanation not excluded (confounding)**: val–test drop attributed to test shift; source-video leakage into random val not ruled out (W1).
- **Confounded attribution**: LoRA gain vs order augmentation/extra training (W3); hybrid vs linear capacity/loss (W5).
- **Mechanism inconsistent with metric**: token-frequency explanation for a per-class AP gap (W4-iii).
- **Selection bias in validation estimates**: best-checkpoint selection on the same split used to report val numbers in Tab. 3 (W2).
- **Sampling bias**: MammalNet "random" subset determined by download availability; long-clip exclusion from the paired comparison.
- No p-hacking or HARKing signals; negative results are reported.

---

## Questions for Authors

1. Do you have any proxy for source-video identity (e.g. near-duplicate frames, cosine similarity of cached states) showing how many validation clips have a near-duplicate in your training subset, and how many test clips do? This decides between the two explanations for the val–test gap.
2. Were the LoRA hyperparameters (rank, LR, epochs, batch) chosen on validation, and what does a frozen hybrid trained with per-clip random orders (multi-order cache) reach?
3. Did you try per-candidate yes/no likelihood scoring for Qwen3.5-4B, and how does it compare with the single-answer likelihood on per-class mAP?
4. Are the dataset-paper baselines in Tab. 1 averaged over the same 127 active test classes, and how does your bootstrap handle classes with no positives in a resample?

---

## Minor Issues

### Language / Precision
- Sec. 5.1: "21 points above the best model in the dataset paper" — give the exact difference (20.9) or say "about 21."
- Sec. 5.4: "loses nothing" for zero-shot; it gains 0.5 (21.1 → 21.6). Say "does not drop."
- Sec. 5.1: "Seeds vary little (±0.2)" — state whether ± is SD or range over 3 seeds; same for the micro-AP ±0.3.
- Sec. 6: "fell below zero-shot (A: 11.0; hybrid: 16.0; zero-shot: 16.3)" — 16.0 vs 16.3 on one split without an interval is not clearly "below"; say "did not exceed."

### Figures and Tables
- Tab. 1: add a column or footnote marking which rows have seeds/CI; add CIs for the zero-shot and LoRA rows.
- Tab. 2: the Tail mAP row has no Δ/CI; add it, since the tail margin is highlighted in the text.
- Tab. 3: Drop column mixes sign convention (−0.5 for a gain, positive numbers for losses); label it "Val − Test."
- Tab. 3 caption: "Domain probe ... (3 seeds)" — report mean ± SD rather than a range.

### Layout
- Remove the `\todo` on AI-use policy before submission; the preamble comment says the CVPR author kit is still to be applied.

---

## Dimension Scores

| Dimension | Score (0-100) | Descriptor | Notes |
|-----------|--------------|------------|-------|
| Originality (20%) | 72 | Strong | First adaptation of a candidate-scoring video LLM to AK; metric-pitfall finding useful |
| Methodological Rigor (25%) | 70 | Adequate–Strong | Good test hygiene and paired bootstrap; confounds in LoRA, hybrid-vs-linear, generative baseline |
| Evidence Sufficiency (25%) | 68 | Adequate | Main numbers solid; shift diagnosis under-identified; single-seed LoRA |
| Argument Coherence (15%) | 74 | Strong | Claims mostly hedged; a few causal statements outrun evidence |
| Writing Quality (15%) | 80 | Strong | Concise, precise, numbers traceable |
| **Weighted Average** | **72** | **Minor Revision** | Workshop calibration |
