# Peer Review Report

## Manuscript Information
- **Title**: Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition
- **Manuscript ID**: anonymous workshop submission (LaTeX draft, main.tex + references.bib)
- **Review Date**: 2026-11-24
- **Review Round**: Round 1
- **Venue**: CVPR-style 8-page double-blind workshop on computer vision for animals

---

## Reviewer Information

### Reviewer Role
Peer Reviewer 2 (Domain)

### Reviewer Identity
Video action recognition researcher working on animal behaviour benchmarks (Animal Kingdom, MammalNet), CLIP/MSQNet-style label-query models, long-tailed multi-label recognition, and video LLMs.

### Review Focus
Whether the paper places itself correctly in the animal-behaviour and video-recognition literature, whether its domain claims are accurate (especially the two "evaluation pitfalls" and the scoring-vs-generation comparison), and whether the contribution is real for the CV-for-animals community.

---

## Overall Assessment

### Recommendation
- [ ] Accept
- [x] **Minor Revision** (for a workshop; the required changes are mostly reframing, one cheap analysis, and added related work)
- [ ] Major Revision
- [ ] Reject

**Overall score: 66 / 100**

### Confidence Score
4 (mostly within my expertise; I have not re-run the MSQNet/ARTEMIS code to confirm the micro-averaging claim myself)

### Summary Assessment
The paper adapts VideoJev, a video LLM whose language-model output head is replaced by a candidate scorer, to Animal Kingdom multi-label behaviour recognition. It reports three results: (i) zero-shot, the scorer beats log-likelihood scoring with its own Qwen3.5-4B backbone on Animal Kingdom (19.9 vs 15.0 per-class mAP) and ties it on a MammalNet subset; (ii) a 3M-parameter hybrid head on cached frozen states reaches 51.5 per-class mAP, and LoRA reaches 57.9; (iii) two evaluation pitfalls: the MSQNet line reports micro-AP under the name "mAP", and a validation split carved from training overestimates test performance by 11 to 13 points.

The work is careful, honest about its limits (Sec. 6 is unusually frank), and directly useful to this community. The metric-confusion finding is the most valuable domain contribution, and I expect it to be cited. My main concerns are about interpretation, not execution. The "official test split is shifted" explanation is not the only one the evidence supports: clip-level leakage of source videos into a random validation split explains the same numbers and fits the dataset paper's own split description. The headline "21 points above the best model in the Animal Kingdom paper" compares a 2026 4B video LLM with 2022 Kinetics-pretrained CNNs and needs a modern frozen-feature baseline next to it. One argument in Sec. 5.3 (token frequency explaining the per-class mAP gap) does not hold for a per-class metric. Related work misses several directly relevant lines. All are fixable within a workshop revision.

---

## Strengths

### S1: The metric-confusion finding is concrete, verified, and important for the field
Sec. 5.4 ("Two metrics under one name") and Table 1 separate per-class mAP (dataset paper) from micro-AP (MSQNet line), and back the claim by pointing to `MultilabelAveragePrecision(average='micro')` in MSQNet's released code and the same in ARTEMIS's code. The demonstration that head A and the linear head have nearly equal micro-AP (66.2 vs 65.5) while differing by 12.7 per-class points is a clear, self-contained illustration of why micro-AP hides the tail. Several Animal Kingdom follow-ups compare these numbers side by side, so this correction is useful.

### S2: Controlled zero-shot comparison of scoring vs generating
Sec. 3.5 and Table 2 hold frames, prompt and name order fixed, use the same backbone, verify the shared-prefix branching against a full forward pass (difference at most 0.007), and report paired-bootstrap intervals. This is a cleaner comparison than most "VLM as classifier" studies, and the MammalNet tie is reported rather than hidden.

### S3: Good long-tail reporting
Head/middle/tail segments are reported for every row of Table 1, matching the Animal Kingdom protocol, and the analysis in Sec. 5.2 places the weakness of the shared scorer in the middle and tail segments (25.8 vs 42.2 tail for A vs linear). This is the right lens for this benchmark.

### S4: Name-order sensitivity is measured and handled
Sec. 3.2 quantifies position bias (49.6% top-1 agreement between two orders; top-1 in the first 20 names on 33-37% of clips vs 14% expected) and averages over three orders; Sec. 5.1 shows that LoRA reduces this sensitivity. Few papers that put a long label list into an LLM prompt check this.

### S5: Negative results are reported
The failed open-vocabulary transfer (Sec. 6, unseen-behaviour mAP falls below zero-shot) and the harm of test-time behaviour descriptions are both useful to people trying the same thing.

---

## Weaknesses

### W1: "The official test split is shifted" is one of two explanations; source-video leakage into the carved validation split fits the evidence at least as well
**Problem**: Sec. 5.4 ("The official test split is shifted from training") and the abstract conclude that "the official test split comes from a different distribution". The evidence is: (a) every method with per-class parameters drops 11-13 points from val to test, (b) k-NN drops 13.1, (c) zero-shot drops nothing, (d) a domain probe gives AUC 0.50 for val-vs-train and about 0.64 for test-vs-train. Each of these is also what you would see if the random validation split (carved at clip level from the training split) contains clips cut from the same YouTube source videos as training clips, while the official test split has less such overlap. k-NN is the method most sensitive to near-duplicates, so its 13-point drop points to leakage as much as to shift. Also, the Animal Kingdom paper describes its own split as clip-level and stratified by action class ("split both the video clips and each action class into 80% train and 20% test"; arXiv 2204.08129, Sec. on action recognition), which is the same kind of split the authors made for validation. If the released test set truly matched that description, all 140 classes would have test positives. The paper's own observation that only 127 do (Sec. 4) suggests the released split differs from the description. That is a useful finding, but it is not discussed.
**Why it matters**: The practical recommendation is different. If the cause is leakage, the lesson is "group clips by source when carving validation" (and test numbers are the honest ones). If it is a shift, the lesson is about robustness. The current wording ("comes from a different distribution") claims more than the evidence supports.
**Suggestion**: (1) Quote the dataset paper's split description and note the 127/140 inconsistency. (2) Run a cheap near-duplicate analysis on the cached `<|decide|>` states. For each val clip and each test clip, compute the maximum cosine similarity to any training clip and plot the two distributions. Also report the val-to-test drop after removing val clips whose nearest training neighbour is above a high-similarity threshold. (3) Reword the conclusion to "the official test split is harder than a random clip-level validation split; consistent with source-video overlap and/or distribution shift", unless (2) settles it.
**Severity**: Major

### W2: The headline comparison with the dataset paper's baselines needs a modern frozen-feature reference point
**Problem**: The abstract and contribution 1 present 51.5 as "against 30.6 for the best model in the Animal Kingdom paper" and Sec. 5.1 says "21 points above". Those baselines are 2022 I3D/SlowFast/X3D models. The frozen heads here read a 4B video LLM with a large-scale pretrained vision encoder. Most of the gap could come from the vision encoder rather than from VideoJev or the LLM. Sec. 6 already admits that the Qwen3.5-4B-state control is missing. A second missing control matters as much to this audience: a linear/ASL head on pooled features of the same frozen vision encoder (or a standard strong video encoder) with no LLM at all.
**Why it matters**: For the CV-for-animals audience the useful question is "should I put a video LLM in my pipeline, or is a linear probe on a good video encoder enough?" The paper cannot answer that yet. The title's emphasis on a "candidate-scoring video LLM" assumes the scorer or LLM is the cause.
**Suggestion**: Add at least one row: the linear-ASL head (same recipe as "Linear") on mean-pooled vision-encoder or merger outputs of the same backbone. These may already be computable from the frozen pipeline. If time allows, also add the Qwen3.5-4B hidden-state control from Sec. 6. Reword the abstract comparison to something like "against 30.6 for the 2022 baselines of the dataset paper". Separately, MSQNet's code is public, and the authors already know it computes micro-AP. Re-evaluating a released MSQNet checkpoint, or a retrained one, with per-class mAP would give the first like-for-like per-class number for the label-query line. That would strengthen both W2 and the pitfall contribution.
**Severity**: Major

### W3: The token-frequency explanation does not apply to per-class mAP
**Problem**: The introduction says likelihood scoring "favours names made of common tokens", and Sec. 5.3 explains the Animal Kingdom gap by "many of Animal Kingdom's 140 names are rare words whose likelihood is dominated by token frequency". The paper's headline metric for that comparison is per-class mAP, which ranks clips within one class. A class-level prior, such as the unconditional log-probability of a name, is roughly a constant added to every clip's score for that class and cancels in per-class AP. The paper notes this kind of invariance itself when it says that summed and length-normalised scores give identical per-class mAP (Sec. 3.5). Name priors do affect micro-AP and MammalNet top-1, but those are not the metrics the explanation is used for.
**Why it matters**: The explanation for the dataset dependence of the main zero-shot claim is not valid as stated, so the scoring-vs-generation discussion needs a different hypothesis. One candidate is that a generative model gives poor *within-class* ranking for rare names because their likelihood barely depends on the video.
**Suggestion**: Restrict the frequency argument to micro-AP and top-1, and for those metrics apply a standard prior correction to the generative baseline: domain-conditional PMI (Holtzman et al., EMNLP 2021) or a content-free prior. This costs one extra pass per name and checks whether the 5.0 micro-AP and the MammalNet top-1 gaps survive calibration. For per-class mAP, state that the comparison measures within-class discrimination.
**Severity**: Major (affects the argument, not the numbers)

### W4: Related work misses directly relevant lines
**Problem**: Sec. 2 omits several lines of work that the paper's claims engage with directly:
- *Video LLMs evaluated on Animal Kingdom.* VideoICL (Kim et al., arXiv 2412.02186) evaluates LLaVA-Video, Qwen2-VL and Oryx on Animal Kingdom recast as 5-way multiple choice, and improves them with in-context learning (training-free adaptation). This qualifies "We are not aware of work that adapts a video LLM to ... animal behaviour recognition" (Sec. 2): narrow the claim to *multi-label* recognition over the full label set and *training* adaptation, and cite it.
- *Animal behaviour video-language pretraining.* EthoCLIP (CVPR 2026) builds AnimalBand from Animal Kingdom, MammalNet and three other datasets. Sec. 6 says its Animal Kingdom results "could not be accessed", but the paper is on CVF Open Access. From what I can see, it reports mAP on AnimalBand and transfer datasets rather than on the Animal Kingdom split, so state that accurately rather than as an access problem.
- *VLMs as classifiers.* Zhang et al. (NeurIPS 2024) show that VLMs underperform CLIP at classification, although the information is linearly decodable from their latents. This is the closest prior evidence for both the generative-vs-readout gap and the strong linear head in Sec. 5.2.
- *Open-vocabulary multi-label video classification.* Gupta et al. (ECCV 2024) are the label-text-query counterpart of the VideoJev head and also report that score ranges differ across concept types, which relates to the "shared scorer bottleneck" in Sec. 5.2.
- *Long-tailed video recognition.* Perrett et al. (CVPR 2023) is the standard recent reference beyond EQL.
- *Option-order bias in LLMs.* Sec. 3.2 measures order sensitivity without citing the existing work (Zheng et al., ICLR 2024; PriDe is an inference-time debiasing alternative to averaging three orders).
**Why it matters**: The novelty claim in Sec. 2 is slightly overstated, and readers from the animal side lack the context to judge the scorer-vs-generation result.
**Suggestion**: Add the references below (about 6 lines in a two-column layout) and narrow the "not aware" sentence.
**Severity**: Minor-to-Major (Major only for the over-broad novelty sentence)

### W5: The MammalNet evidence is too thin for "dataset-dependent"
**Problem**: Sec. 4 calls the MammalNet subset "random" but then says it was "determined by which source videos we downloaded". That is a convenience sample, not a random one. 666 of 695 clips were scored by both models, and the 29 excluded are the longest. MammalNet is single-label with 12 coarse classes, so it tests a different regime (few, everyday labels) than the multi-label task the paper is about. Contribution 2 and the conclusion ("at least as accurate as its own generative backbone") therefore rest on one dataset where the scorer wins and one non-random subset where it slightly loses.
**Why it matters**: The claim that the advantage is dataset-dependent could be right, but the paper has not shown it.
**Suggestion**: Call the subset a convenience sample and report its class distribution against the full test set. Better, test the vocabulary hypothesis on Animal Kingdom itself: rerun the zero-shot comparison with a 12-to-20-name subset of frequent, everyday behaviour names, or with paraphrased names. That separates "label vocabulary" from "dataset". Otherwise keep the conclusion at "better on Animal Kingdom; not better on a MammalNet subset".
**Severity**: Minor

---

## Detailed Comments

### Title & Abstract
- "Cheap adaptation" fits the frozen heads (minutes) but less so LoRA (16 GPU-hours on a 48 GB card). That is still cheap by video-LLM standards, but say so explicitly or scope the word to the frozen-head result.
- Abstract: "against 30.6 for the best model in the Animal Kingdom paper" should say these are 2022 baselines (see W2).
- Abstract: "the official test split is shifted from the training split" should be softened (see W1).

### Introduction
- "94 of the 140 behaviours have fewer than 100 training clips": the dataset paper defines the head/middle/tail segments by sample count without stating whether that means training or total samples. Say which one you used.
- "...which costs extra decoding work for every candidate and favours names made of common tokens": see W3. The second half applies to micro/top-1 metrics only.

### Literature Review
- **Coverage**: see W4. The animal-specific coverage (AK, MammalNet, MSQNet, AnimalMotionCLIP, ARTEMIS, Animal-Bench) is good. The general video-recognition and LLM-as-classifier context is thin.
- **Integration quality**: brief but analytical. The sentence on metric incompatibility is a good example of synthesis rather than listing.
- **Research gap**: convincing for "candidate scoring for multi-label animal behaviour". Over-broad as currently worded (VideoICL).

### Framework / Positioning
- The hybrid head (Eq. 2) is a per-class linear classifier plus a text-query (name-embedding) score. Conceptually, this is the same combination used in label-query models (MSQNet-style queries; CLIP-adapter-style residual heads). Saying so in one sentence in Sec. 3.3 or 5.2 would let domain readers place the result, and makes the finding "the name-based score adds +3.6 over a per-class head" easier to interpret.
- Sec. 5.2's diagnosis ("the bottleneck is the shared scorer ... one projection of its name state") is plausible and supported by the ablations. Note that the inputs differ too: Linear reads only `h_d`, while A reads `h_d` and 140 `h_c`, with a fixed scale of 10 and a single bias. A per-class learned bias alone (140 parameters) is a cheap ablation that isolates calibration from representation, and long-tail work usually tries it first (logit adjustment).

### Academic Argument Quality
- **Factual accuracy**:
  - "the per-class block is from the dataset paper (its Table 2)": consistent with my reading (I3D 16.48, SlowFast 20.46).
  - "per-class mAP, the official Animal Kingdom metric": the dataset paper names mAP and reports segment-wise mAP without giving the averaging formula. Per-class is the natural reading of segment-wise mAP, but say what supports it (e.g. the released Animal Kingdom evaluation code, if it exists). Your pitfall argument relies on this.
  - The 127/140 test classes with positives conflicts with the dataset paper's described per-class 80/20 split (W1). Mention it.
- **Argument logic**: W1 (alternative explanation), W3 (per-class invariance).
- **Terminology**: "behaviour" and "action" are used interchangeably with the dataset's "action recognition" task. That is fine, but use one term in the tables. "Open vocabulary" in Sec. 6 is used correctly (held-out names). "Domain probe" is clear.

### Results
- Table 1: the LoRA row is one seed and a second look at test. That is disclosed, but bold-facing 57.9 next to the 3-seed 51.5 invites over-reading. Consider marking the LoRA row with a dagger instead of bold.
- Table 1: the micro-AP comparison with ARTEMIS (79.8) is properly hedged in the text ("We do not claim state of the art").
- Table 2: the 1.8x speed claim is specific to the prefix-branching implementation of the baseline. State that the baseline already uses shared-prefix KV caching, so the speedup is a lower bound against naive per-name scoring, which is the more common practice.
- Table 3: add the per-segment drop (head/mid/tail), or one sentence. The text says "the drop appears in every frequency bin", so show it.

### Discussion / Limitations
- Sec. 6 is a strength. The two attribution controls it lists (Qwen states, trained generative baseline) are the right ones. Add the vision-encoder-only probe (W2) as a third.
- An ecology-facing paragraph would help this audience: which behaviours gain most from the LLM features (e.g. social behaviours such as allo-grooming vs locomotion), and whether gains hold across taxonomic classes (Animal Kingdom provides animal class metadata). Even a short per-class gain figure would make the paper more relevant to animal researchers than to LLM researchers.

### Conclusion
- "Zero-shot it is at least as accurate as its own generative backbone": on MammalNet the point estimate is lower (-2.7 top-1, CI touching 0). "Comparable on MammalNet, better on Animal Kingdom" is more accurate.

### References
- `qwen35` is a blog citation. Acceptable for a model card, but check whether a technical report exists by camera-ready.
- `zhong2024animalmotionclip`: key says 2024, year field says 2025 with a 2024 workshop note. Make these consistent and cite the CVPR 2024 workshop venue if that is the archival version.
- `bibliographystyle{plain}` should be switched to the CVPR style (the authors already note this).

---

## Missing Key References (all verified to exist during this review)

1. **VideoICL: Confidence-based Iterative In-context Learning for Out-of-Distribution Video Understanding.** Kim, Park, Lee, Yeo, Hwang. arXiv:2412.02186. https://arxiv.org/abs/2412.02186 . Evaluates video LMMs (LLaVA-Video-7B, Qwen2-VL-7B, Oryx-1.5) on Animal Kingdom as 5-way multiple choice, with training-free in-context adaptation. Needed to qualify the novelty sentence in Sec. 2.
2. **EthoCLIP: Ontology-Enhanced Video-Language Pretraining for Animal Behavior Understanding.** CVPR 2026. https://cvpr.thecvf.com/virtual/2026/poster/40043 (supplement on CVF Open Access: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Jing_EthoCLIP_Ontology-Enhanced_Video-Language_CVPR_2026_supplemental.pdf). Animal-behaviour video-language pretraining on AnimalBand, built partly from Animal Kingdom and MammalNet. Fix the "could not access" statement in Sec. 6.
3. **Why are Visually-Grounded Language Models Bad at Image Classification?** Zhang, Unell, Wang, Ghosh, Su, Schmidt, Yeung-Levy. NeurIPS 2024. arXiv:2405.18415. https://arxiv.org/abs/2405.18415 . Generative VLMs underperform CLIP at classification while the information remains decodable from latents. Direct context for Secs. 5.2 and 5.3.
4. **Open Vocabulary Multi-Label Video Classification.** Gupta et al. ECCV 2024. arXiv:2407.09073. https://arxiv.org/abs/2407.09073 . The label-text-query counterpart for multi-label video. Relevant to the shared-scorer bottleneck and the open-vocabulary negative result.
5. **Use Your Head: Improving Long-Tail Video Recognition.** Perrett, Sinha, Burghardt, Mirmehdi, Damen. CVPR 2023. arXiv:2304.01143. https://openaccess.thecvf.com/content/CVPR2023/html/Perrett_Use_Your_Head_Improving_Long-Tail_Video_Recognition_CVPR_2023_paper.html . Standard recent long-tail video reference.
6. **Large Language Models Are Not Robust Multiple Choice Selectors.** Zheng, Zhou, Meng, Zhou, Huang. ICLR 2024. arXiv:2309.03882. https://arxiv.org/abs/2309.03882 . Option-order/selection bias and PriDe debiasing, relevant to Sec. 3.2.
7. **Surface Form Competition: Why the Highest Probability Answer Isn't Always Right.** Holtzman, West, Shwartz, Choi, Zettlemoyer. EMNLP 2021. https://aclanthology.org/2021.emnlp-main.564 . Domain-conditional PMI calibration for the generative baseline (W3).

---

## Questions for Authors

1. Are Animal Kingdom clips from the same YouTube source video present in both your training and validation splits? Can you estimate this from near-duplicate similarity of cached states (W1)? What is the val-to-test drop once high-similarity val clips are removed?
2. Which 13 behaviours have no test positives, and are they in the tail? Does this match the per-class 80/20 split the dataset paper describes?
3. What per-class mAP does a linear-ASL head reach on pooled vision-encoder features of the same backbone, with no LLM?
4. Does the generative baseline's micro-AP (12.0) and MammalNet top-1 change after domain-conditional PMI calibration?

---

## Minor Issues

### Language / Grammar
- Sec. 4 "Data": "a random subset of the test split ... determined by which source videos we downloaded". Contradictory; use "convenience subset".
- Sec. 5.2: "per-class capacity helped only without normalisation (49.1), still below linear (61.0)". These are validation numbers next to test numbers elsewhere in the same section. Mark them "(val)" inline.

### Citation Format
- See References above (AnimalMotionCLIP year, bib style).

### Figures and Tables
- The paper has no figure. One small figure (per-class AP gain of hybrid over the X3D-EQL baseline, sorted by training frequency, or the val/test scatter for W1) would use the remaining space well at a workshop.
- Table 1 caption is long. Move the dagger explanation into a footnote.

### Layout
- The template is still generic two-column (acknowledged in the preamble comment). Switch to the official CVPR workshop kit before submission and check the 8-page limit.

---

## Dimension Scores

| Dimension | Score (0-100) | Descriptor | Notes |
|-----------|--------------|------------|-------|
| Originality (20%) | 68 | Adequate/Strong | First multi-label AK study with a hidden-state video-LLM readout; metric-pitfall finding is new and useful |
| Methodological Rigor (25%) | 66 | Adequate | Careful protocol and bootstrap; missing vision-encoder and backbone controls; MammalNet convenience sample |
| Evidence Sufficiency (25%) | 62 | Adequate | Shift claim under-determined (W1); dataset-dependence claim thin (W5) |
| Argument Coherence (15%) | 64 | Adequate | Token-frequency argument does not hold for per-class mAP (W3) |
| Writing Quality (15%) | 76 | Strong | Concise, transparent, well-hedged in most places |
| Literature Integration (optional) | 58 | Adequate/Weak | Animal-specific coverage good; general video/LLM context missing (W4) |
| **Weighted Average** | **66** | **Minor Revision** | Workshop-appropriate; fixes are reframing + one cheap analysis + related work |
