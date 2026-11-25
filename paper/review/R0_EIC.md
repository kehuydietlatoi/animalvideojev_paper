# Peer Review Report

## Manuscript Information
- **Title**: Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition
- **Manuscript ID**: Anonymous workshop submission (CV4Animals-style workshop at CVPR)
- **Review Date**: 2026-11-24
- **Review Round**: Round 1

---

## Reviewer Information

### Reviewer Role
EIC (Program Chair)

### Reviewer Identity
Program chair of a CV4Animals-style CVPR workshop (computer vision for animal behaviour). 8-page double-blind workshop papers; audience mixes CV researchers and ecologists/ethologists. Acceptance is selective but rewards useful, honestly scoped results and community-relevant benchmark insights over SOTA claims.

### Review Focus
Fit with the workshop, size and originality of the contribution, whether the claims (title, abstract, contributions, conclusion) match the evidence, and whether the "evaluation pitfalls" section is reliable enough to change how the community reports Animal Kingdom results. I leave detailed methodology to R1 and the literature to R2.

---

## Overall Assessment

### Recommendation
- [ ] Accept
- [x] **Minor Revision** (accept-leaning, conditional on the claim corrections below)
- [ ] Major Revision
- [ ] Reject

**Overall score: 69 / 100**

### Confidence Score
4: High confidence. Within my area: animal behaviour benchmarks, video recognition, video LLM readouts.

### Summary Assessment
The paper adapts VideoJev-4B, a video LLM whose output head is replaced by a scorer over candidate-marker hidden states, to 140-way multi-label behaviour recognition on Animal Kingdom. It makes three claims. (i) Zero-shot, the scorer beats log-likelihood scoring with its own Qwen3.5-4B backbone (19.9 vs 15.0 per-class mAP) and is 1.8x faster; on MammalNet the two are tied. (ii) A 3.0M-parameter hybrid head on cached frozen states reaches 51.5 +/- 0.2 per-class mAP, and LoRA reaches 57.9. (iii) Published Animal Kingdom numbers mix per-class and micro-averaged AP, and a validation split carved from training data overstates test performance by 11-13 points. The paper is honest about its scope. Bootstrap CIs, seeds, a declared two-look test protocol and a candid limitations section are better than typical workshop practice. The metric-confusion finding is useful to this community on its own.

There are three main weaknesses. First, the gains cannot yet be attributed to the candidate-scoring design: there is no Qwen3.5 backbone control and no vision-encoder-only probe. Second, the "test split is shifted" reading is presented as established, but validation leakage from shared source videos is an equally plausible cause. Third, a few claims are worded more strongly than the evidence: "at least as accurate" on MammalNet, "single forward pass" while the headline numbers average three passes, and "minutes" without counting the cost of building the cache. All three can be fixed by rewording plus one or two cheap experiments, so I recommend Minor Revision.

---

## Strengths

### S1: A useful community finding on metric confusion (Sec. 5.4, Table 1)
The paper shows that MSQNet, and by the authors' reading of the released code ARTEMIS, report micro-AP as "mAP", while the dataset paper reports per-class mAP. The same model scores 35.1 per-class but 66.2 micro-AP (head A). This explains a puzzling 30.6-vs-79.8 jump in the literature. Splitting Table 1 into separate "per-class" and "micro" literature blocks is a clear and fair way to show it. CV4Animals readers will cite this.

### S2: Controlled zero-shot comparison between scoring and generation (Sec. 3.5, Table 2)
The comparison holds frames, prompt and name order fixed. It checks that shared-prefix branching is exact (difference <= 0.007), notes that summed and length-normalised scores give the same per-class ranking, and reports paired-bootstrap CIs. The paper does not oversell the result on Animal Kingdom and openly reports the MammalNet tie or reversal.

### S3: Disciplined protocol and reporting
All selection is done on validation. The test set was opened twice, and the paper says so explicitly (Sec. 4 "Protocol"). Results cover 3 seeds for the hybrid and CIs on the key differences. Training cost is stated (16 h, 34 GB peak). The cached head is shown to reproduce live logits exactly. This is above the bar for a workshop.

### S4: Honest negative results (Sec. 6)
The paper reports three negative findings: open vocabulary collapses after training (unseen mAP 16.0 vs zero-shot 16.3), test-time context hurts trained heads by 13-18 points, and the bottleneck analysis in Sec. 5.3 shows widening or rescaling the shared projection does nothing. These are informative, and workshop papers rarely include them.

### S5: Strong practical recipe for the ecology audience
Going from 21.6 to 51.5 per-class mAP with a 3M-parameter head on frozen features, with tail mAP from 20.0 to 45.3, matters in practice for long-tailed field data. Labs without large GPU budgets can use it.

---

## Weaknesses

### W1: The gains are not attributed to the candidate-scoring design (Critical for framing, cheap to address)
**Problem**: The title and contribution 1 credit a "candidate-scoring video LLM", but Sec. 6 "What the gains can be attributed to" admits that no head was trained on original Qwen3.5-4B states. The only evidence that the VideoJev scorer adds anything after training is hybrid vs linear (+3.6 [+2.1, +5.0], Sec. 5.1). The linear head alone (47.8) already accounts for most of the 51.5, and it reads one `<|decide|>` state that any decoder LLM provides. There is also no probe on the frozen vision encoder (or merger) output alone. That probe would show whether the 4B language model is needed at all.
**Why it matters**: A reader cannot tell whether the result is "VideoJev's training helps" or "frozen features from any large video model plus a linear probe beat a 2022 X3D". The second is much less novel. The comparison with 30.6 (abstract, contribution 1, Sec. 5.1 "21 points above") is a comparison across backbone generations and adds little.
**Suggestion**: With the caching pipeline already in place, run two cheap controls: (a) linear/ASL on the last-token state of base Qwen3.5-4B with the same prompt and the 140 names, and (b) linear on mean-pooled vision-encoder tokens. If time is short, at least retitle or reframe. For example, "Cheap Adaptation of a Frozen Video LLM..." with the candidate-scoring claim limited to the zero-shot result and the hybrid-vs-linear delta. Also drop "21 points above the best model in the dataset paper" from the abstract or qualify it ("a 2022 supervised baseline with a far smaller backbone").
**Severity**: Critical (wording fix at minimum; experiment strongly recommended)

### W2: "Official test split is shifted" may instead be validation leakage (Major)
**Problem**: Sec. 5.4 and the abstract conclude that "the official test split comes from a different distribution". The evidence is a domain probe (val vs train AUC 0.50, test vs train AUC about 0.64) and an 11-13 point val-to-test drop for every method with per-class parameters, including k-NN. The authors note that Animal Kingdom releases no source-video identifiers. A random stratified carve of training clips will therefore put clips cut from the same source video into both train and val. That explains every observation equally well: the probe cannot separate val from train because they share sources, k-NN is inflated on val because near-duplicates exist, the zero-shot model shows no drop because it uses no training labels, and the head-A drop is smaller because it has fewer per-class parameters. Under this reading the official test set is split by source and is the honest one, and "shift" is the wrong word.
**Why it matters**: This is the paper's most quotable community claim. If the wording is wrong, it will mislead people about the benchmark.
**Suggestion**: Test the leakage hypothesis directly. (a) For each val clip, find the nearest training clip in `<|decide|>` state (or by perceptual hash of frames) and compare the distribution of nearest-neighbour distances for val vs test. If val has a heavy mass of near-duplicates, it is leakage. (b) Group clips by filename prefix or metadata if any exists, and re-carve val by group. If neither test is feasible, reword to "a validation split carved at random from training overestimates test performance by 11-13 points, consistent with either a train/test distribution shift or source-level overlap between training and carved validation clips". The practical recommendation stays the same, and the paper keeps it.
**Severity**: Major

### W3: Overstated or loosely worded claims (Major, wording only)
**Problem**: Four claims go beyond the evidence.
- (a) Sec. 5.3 (last sentence) and the conclusion say the scorer is "at least as accurate as its own generative backbone zero-shot". On MammalNet it is 2.7 points lower in top-1 (CI [-5.3, 0.0]) and 2.1 lower in mAP. That is a tie or a small loss, not "at least as accurate".
- (b) The abstract, intro and conclusion stress "a single forward pass", but every headline number in Table 1 (21.6, 51.5, 57.9) averages three name orders, so three forward passes. The 1.8x speed-up is measured with one order, and three-order inference costs about 1.6x the generative baseline. Sec. 3.2 reports that the top-1 agrees on only 49.6% of clips between two orders, which is a real weakness of the design and belongs in the discussion.
- (c) "A few minutes of GPU time per head" (abstract, Sec. 3.3, conclusion) leaves out the cost of building the cache: 24K training clips plus 3 orders on 8.5K val/test clips through a 4B video LLM. Calling the method "cheap" requires stating that cost.
- (d) Contribution 3 says the shift is one that "a random validation split cannot reveal". This depends on W2.
**Suggestion**: (a) Replace with "comparable on MammalNet (within 3 points), clearly better on Animal Kingdom". (b) State in the abstract and in the Table 1 caption that the headline results use 3 passes, and give the one-order numbers next to them (e.g., hybrid 1-order test mAP). LoRA reduces the order gap to 1.5 points, which is a nice point to make here. (c) Report the GPU-hours for caching in Sec. 3.3, and put cache cost plus head cost in the "Trained params" column or in a short cost paragraph.
**Severity**: Major

### W4: Comparisons with literature and missing baselines (Major)
**Problem**: The per-class comparison uses only the 2022 dataset-paper baselines (I3D/SlowFast/X3D). The MSQNet line is compared only on micro-AP, and Sec. 5.1 adds "we could not access the ARTEMIS paper's protocol text". EthoCLIP is named in Sec. 6 but not cited. No modern video foundation model (e.g., a VideoMAE/InternVideo-class linear probe) or CLIP-style zero-shot baseline is evaluated on the same protocol.
**Why it matters**: Readers cannot tell where a frozen-video-LLM probe sits against the obvious cheap alternative: a linear probe on a modern video encoder, scored per class.
**Suggestion**: (a) MSQNet's code is public, and the authors already read it. Re-evaluate its released checkpoint, or retrain it, with per-class mAP. One row of MSQNet per-class mAP on the official test split would make Table 1 apples-to-apples and turn the pitfall into evidence. (b) Add one linear-probe row on a standard pretrained video encoder (this overlaps with W1b). (c) Cite EthoCLIP properly. Obtain the ARTEMIS paper (it is published in IJMLC). The sentence "we could not access" reads poorly in a submission, so remove it.
**Severity**: Major

### W5: Weak connection to animal behaviour (Minor for the score, important for fit)
**Problem**: The paper is entirely about aggregate mAP. There is no figure, no qualitative example, and no analysis of which behaviours or taxa benefit. Both the open-vocabulary failure and the order sensitivity have direct ethological consequences (new behaviours, reproducibility), but these are not discussed for practitioners.
**Why it matters**: CV4Animals reviewers and attendees include ecologists. A paper with one architecture figure and one per-behaviour analysis will be read and reused much more.
**Suggestion**: Add (a) a small method figure (prompt layout with `<|option_end|>` and `<|decide|>` markers, cached states, and the hybrid head). (b) A per-behaviour AP-gain plot (hybrid vs zero-shot, sorted by training frequency) or a short list of the behaviours that gain and lose most. (c) 2-3 sentences on what the results mean for a field user: accuracy on the tail, the need to fix the name order, and the fact that open-vocabulary use requires the zero-shot head. The space is available because the paper is below 8 pages.
**Severity**: Minor

---

## Detailed Comments

### Journal (Workshop) Fit
In scope. The paper covers multi-label animal behaviour recognition on the standard benchmark (Animal Kingdom) plus MammalNet, uses foundation models, and adds benchmark hygiene. The topic is timely as video LLMs move into ecology. Its framing is still CV-centric (see W5). The length fits the 8-page limit.

### Originality
Moderate. The method is an existing model (VideoJev) plus standard probes (linear/ASL, LoRA) and a sum-of-heads hybrid. The new contributions are (i) the first application of a candidate-scoring video LLM readout to multi-label animal behaviour, (ii) the controlled scoring-vs-generation comparison, and (iii) the metric and validation findings on Animal Kingdom. Contribution (iii) is the most original and most citable. Contributions (i) and (ii) are incremental but appropriate for a workshop.

### Significance
For practitioners, a frozen 4B model plus a 3M head with tail mAP around 45 is a meaningful baseline. For the benchmark, separating per-class mAP from micro-AP could fix how the field reports results. Significance depends on W1 (is the VideoJev-specific design needed?) and W2 (is the "shift" real?).

### Structural Coherence
The chain from title through abstract, contributions and results to conclusion is mostly consistent. The paper does not over-promise on SOTA (Sec. 5.1 explicitly disclaims it). The mismatches are those in W3: "single forward pass" vs the 3-order headline numbers, and "at least as accurate" vs the MammalNet numbers. Sec. 5.3 ("What the head needs") mixes validation numbers (40.6, 44.2, 49.1, 61.0) with test numbers from Table 1 in the same paragraph. Label each number "(val)" or "(test)". Also, head A's validation mAP is given as 40.1 in Table 3 but as 40.6 in Sec. 5.3. Explain the difference (one order vs three orders?).

### Title & Abstract
"Cheap" is informal and partly unsupported until the cache cost is reported (W3c). Consider "Frozen-Backbone Adaptation of..." or keep "cheap" and quantify it. The abstract is dense but complete. It should say "three name orders" for the headline numbers, and it should not imply that the 51.5 vs 30.6 gap is a like-for-like comparison.

### Conclusion
It is concise and lists the right next steps (backbone control, trained generative baseline, longer adaptation). Fix "at least as accurate" (W3a). Make the benchmark advice match whatever W2 finds.

---

## Questions for Authors
1. What is the per-class test mAP of a linear/ASL head trained on base Qwen3.5-4B last-token states, and on vision-encoder features alone? These numbers decide whether the title's "candidate-scoring" framing holds.
2. Do carved-validation clips have near-duplicate training neighbours (same source video) at a markedly higher rate than official test clips? If so, would you rephrase "test shift" as "validation leakage"?
3. What are the one-order test numbers of the frozen hybrid (we know LoRA loses only about 1.5 points on val)? What is the total GPU time to build the training and evaluation cache?
4. What is the per-class mAP of MSQNet (released checkpoint or code) on the official test split?

---

## Minor Issues

### Language / Text
- Abstract: "even $k$-nearest neighbours, by 11 to 13 points": k-NN drops 13.1. Make the range "11 to 13" consistent with Table 3 (11.6-13.2).
- Sec. 5.1: "+6.5" (vs seed-0 head) and Sec. 5.4 "+6.4" (vs 3-seed mean) both describe the LoRA gain. Say once which reference each uses.
- Sec. 3.2: "the top-1 falls among the first 20 listed names on 33-37% of clips instead of the expected 14%". Good finding. Say which model (zero-shot?) and which split.
- Sec. 4 Data: "one corrupt video skipped": 21,587 + 2,417 = 24,004, so make clear which side lost the clip.

### Citation Format
- EthoCLIP (Sec. 6) is mentioned without a citation. Add the bib entry.
- `zhong2024animalmotionclip`: the key says 2024 and the note says CV4Animals 2024, but year = 2025. Make them consistent (cite the workshop version).
- `qwen35` is a blog post; acceptable, but use a technical report if one exists.
- The bib style is `plain`. Switch to the CVPR style (`ieee_fullname`) as the preamble comment notes.

### Figures and Tables
- There is no figure at all. Add a method diagram (W5).
- Table 1: the "Backbone" column value "trained" for literature rows is uninformative. Use the actual backbone (X3D-M, CLIP ViT-B/16, etc.). Also add an "Inference passes" column, or a footnote that our rows use 3 passes.
- Table 1: the AnimalMotionCLIP row is placed under micro-AP although the caption says its averaging is unknown. Mark it with a distinct symbol.
- Table 2: give the CI for the tail difference as well. It is the largest margin and is emphasised in the text.

### Layout / Submission Hygiene (must-fix before submission)
- The red `\todo{adapt to the venue's AI-use policy}` in the "Data, Ethics and AI Use" section would print in the review PDF. Remove it and write the final statement.
- The generic `article` preamble must be replaced with the official CVPR workshop kit (review mode, line numbers, paper ID), as the file header notes.
- Anonymity: the supplementary repository link must be anonymised (e.g., anonymous.4open.science).
- The source has LaTeX comments that point to an internal log ("step 24", "ak_eval/FINDINGS.md"). They are harmless in the PDF but should be stripped if the source goes to arXiv.

---

## Recommendation to Peer Reviewers
- **R1 (Methodology)**: Check the validation-leakage vs test-shift argument (W2) and the domain-probe design. Check the hybrid-vs-linear bootstrap (is it paired over the same 3-order scores?). Check that selecting the best checkpoint by validation mAP is not affected by the leakage concern. Check whether the generative baseline is a fair, strong version of generation (e.g., would yes/no per-behaviour prompting do better?).
- **R2 (Domain)**: Check the literature coverage for animal behaviour (EthoCLIP, other multi-label animal datasets, CLIP-style zero-shot behaviour work). Check whether the MSQNet/ARTEMIS micro-AP reading of the released code is correct.
- **R3 (Perspective)**: Assess usefulness for ecologists: order sensitivity, open-vocabulary loss, compute requirements (48 GB GPU) and what a field user should take away.

---

## Dimension Scores

| Dimension | Score (0-100) | Descriptor | Notes |
|-----------|--------------|------------|-------|
| Originality (20%) | 62 | Adequate | Existing model plus standard probes; the metric/validation findings are the novel part |
| Methodological Rigor (25%) | 68 | Adequate | Good protocol (CIs, seeds, declared test looks); missing backbone/encoder controls; leakage alternative not ruled out |
| Evidence Sufficiency (25%) | 66 | Adequate | Main numbers solid; attribution and "shift" claims under-supported; LoRA single seed |
| Argument Coherence (15%) | 75 | Strong | Mostly consistent; a few overstated phrases (W3) |
| Writing Quality (15%) | 80 | Strong | Clear and compact; needs a figure and val/test labelling in Sec. 5.3 |
| Literature Integration (optional) | 62 | Adequate | EthoCLIP uncited; no modern video-encoder baselines |
| Significance & Impact (optional) | 70 | Strong | Metric pitfall finding likely to be cited |
| **Weighted Average** | **69** | **Minor Revision** | Accept-leaning for a workshop once W1 wording, W2 and W3 are fixed |
