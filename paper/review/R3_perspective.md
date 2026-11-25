# Peer Review Report

## Manuscript Information
- **Title**: Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition
- **Manuscript ID**: Anonymous workshop submission (CVPR-style workshop on computer vision for animals)
- **Review Date**: 2026-11-24
- **Review Round**: Round 1

---

## Reviewer Information

### Reviewer Role
Peer Reviewer 3 (Perspective)

### Reviewer Identity
A behavioural ecologist and ethologist who uses computer-vision tools in field studies and camera-trap and fixed-camera monitoring. I build ethograms, score behaviour from video, and pick tools under limited budgets for compute and labelling. I am an outsider to video-LLM engineering and do not assess the statistical design (R1) or how complete the literature coverage is (R2).

### Review Focus
What do the behaviour labels and metrics mean for a biologist? Would the reported gains carry over to real monitoring footage? Is "cheap" true for a practitioner's full workflow? What practical and ethical consequences follow from deploying such a recogniser?

---

## Overall Assessment

### Recommendation
- [ ] Accept
- [x] **Minor Revision**: the changes I ask for are mainly about framing, extra reporting from data the authors already have, and a fuller statements section. Nothing below calls for new large experiments, but some of them would strengthen the paper a lot.
- [ ] Major Revision
- [ ] Reject

### Confidence Score
3. I am confident about the ecological and deployment points but less so about video-LLM conventions.

### Summary Assessment
The paper adapts VideoJev-4B, a video LLM whose output head is replaced by a candidate scorer, to Animal Kingdom's 140-behaviour multi-label task. With the backbone frozen, a 3M-parameter hybrid head on cached states reaches 51.5 per-class mAP, against 30.6 for the dataset paper's best model. LoRA raises this to 57.9. In a matched zero-shot comparison, the scorer beats generative log-likelihood scoring on Animal Kingdom and ties on MammalNet. The paper also documents two benchmark pitfalls: per-class and micro AP are mixed in the literature, and the official test split is shifted from the training split.

From a field-practitioner's view, the paper is unusually honest. Its negative results (open vocabulary collapses after training, test-time context hurts, a validation split overstates accuracy by 11 to 13 points) are exactly what users need to know. Its main weakness is framing. "Cheap" counts only head training. It leaves out the cost of caching and running a 4B model on every clip, and it says nothing about a monitoring setting. The paper also treats the 140 labels as interchangeable class indices, with no look at which kinds of behaviour gain and no calibration or operating-point analysis. The name-order instability (49.6% top-1 agreement) is a reliability problem for users, and the paper reports it only as a preprocessing detail. The finding with the most practical value, that shift between splits erodes per-class parameters, is presented as a benchmark quirk rather than a warning about deployment. All of this can be fixed within the page limit, so I recommend minor revision.

---

## Strengths

### S1: Negative results that matter to practitioners
Sec. 6 says plainly that open-vocabulary scoring does not survive training (unseen-behaviour mAP 16.0 vs. 16.3 zero-shot), and that long test-time context lowers trained heads by 13 to 18 points. Ecologists often hope a language-conditioned model will let them "just type in" their own ethogram. This paper gives direct evidence that, after supervised adaptation, it will not. That saves practitioners time.

### S2: The validation/test shift analysis (Sec. 5.4, Table 3)
Several checks together make a convincing case that the official test split comes from a different distribution: the k-NN control, the domain probe AUC (0.50 vs. about 0.64), the zero-shot model's zero drop, and the drop in every frequency bin. Conclusions from camera-trap work (e.g., Beery et al. 2018) say that held-out locations, not random splits, are what predict deployment performance. This result is the same lesson, found again on a behaviour benchmark. It deserves to be framed that way (see W3).

### S3: The metric-hygiene contribution (Sec. 5.4, "Two metrics under one name")
Showing that published Animal Kingdom "mAP" numbers mix per-class and micro averaging, with gaps of more than 30 points for the same model, helps ecologists choose tools from the literature. Micro-AP hides rare behaviours, and rare behaviours are often the biologically interesting ones (allo-grooming, courtship, aggression).

### S4: Low training cost of the frozen-head recipe
A head that trains in minutes on cached states, with seed variation of ±0.2, is attractive for groups without large GPU budgets. It allows fast iteration when an ethogram is revised.

### S5: Controlled scorer-vs-generator comparison
Same frames, same prompt, same name order, and paired bootstrap intervals (Table 2). Reporting that MammalNet does not favour the scorer is a sign of calibrated claims.

---

## Weaknesses

### W1: "Cheap" covers only part of the cost a practitioner pays
**Problem**: The title, abstract and Sec. 3.3 stress "a few minutes of GPU time per head". But every clip, for training and for deployment, must first pass through a 4B video LLM at 8 fps. That takes 0.70 s per short clip on an RTX 6000 Ada (48 GB), or 2.1 s with three name orders, and 6.56 s per MammalNet clip (Table 2). LoRA takes about 16 hours on the same GPU. Building the cache (about 30K clips × 1 to 3 orders) is never costed. No comparison is given with the throughput of X3D or SlowFast, which run on much cheaper hardware.
**Why it matters**: A camera-trap or fixed-camera project produces thousands to millions of clips per season. For such a project the bottleneck is inference over the whole archive, not training the head. Readers may come away thinking the method is cheap to deploy when only the adaptation step is cheap.
**Suggestion**: Add a short cost paragraph or table row: GPU-hours to build the cache, GPU-hours of inference per 1,000 clips (or per hour of footage), minimum GPU memory, and the same figures for an X3D baseline if available. Consider changing the title to "Cheap Head Adaptation..." or say in the abstract that cheapness refers to training. Mention whether 1-order inference after LoRA (Sec. 5.1: three orders add only 1.5 points) is the practical recommendation.
**Severity**: Major

### W2: Name-order sensitivity is a reliability problem, not a preprocessing detail
**Problem**: Sec. 3.2 reports that two random orderings of the same 140 names agree on the top-1 behaviour for only 49.6% of clips, and that primacy bias puts the top-1 among the first 20 names on 33–37% of clips. The fix (averaging three orders) triples inference cost. Order averaging adds 5.7 validation points to the frozen hybrid.
**Why it matters**: For an ethologist, a classifier whose answer for the same clip changes with an arbitrary list order fails basic inter-observer-style reliability. The order bias also produces systematic error: behaviours listed early would be over-reported in time budgets. This is the kind of hidden bias that corrupts downstream ecological inference.
**Suggestion**: Report order agreement (or Cohen's κ between orders) for the zero-shot, hybrid and LoRA models in one small table or sentence. State the residual order sensitivity after LoRA. Frame it as a reliability property in the Discussion. Animal-behaviour practice already has the vocabulary for this: intra-observer reliability (Martin & Bateson 2007).
**Severity**: Major

### W3: Little discussion of transfer to real monitoring footage
**Problem**: Animal Kingdom is curated, mostly online footage: well-framed, daylight, often single focal animals. Field monitoring footage is quite different: camera traps with IR night frames, motion blur, partial bodies, empty triggers, and fixed cameras at one site. The paper's own Sec. 5.4 shows that a hidden shift costs per-class parameters 11–13 points, while the zero-shot model loses nothing. The paper does not draw the obvious deployment implication: under a real shift, the trained heads' gains may shrink much more, and the zero-shot or name-based component may be more robust.
**Why it matters**: The intro motivates the work by "ecology, conservation and welfare monitoring" (Sec. 1, para. 1), but it gives no citation and the results never come back to it. Workshop readers from ecology will want to know what to expect on their own footage.
**Suggestion**: (a) Add 2–3 sentences in Sec. 5.4 or 6 linking the shift result to the camera-trap domain-shift literature (Beery et al. 2018; Koh et al. 2021, iWildCam in WILDS) and stating the deployment implication. (b) Since the domain probe exists, report which attributes separate test clips if any can be measured: species or taxon mix, clip length, resolution, night versus day. (c) Optional and higher value: test the frozen hybrid zero-shot on a small camera-trap behaviour set (e.g., PanAf20K, Brookes et al. 2024) with label mapping, or at least name this as the key next step in the Conclusion.
**Severity**: Major

### W4: Behaviour labels are treated as interchangeable indices; no breakdown by behaviour type or taxon
**Problem**: Results are given only as aggregates (overall, head/middle/tail). Animal Kingdom's 140 labels mix several kinds of behaviour: states such as *Sleeping* and *Swimming*, short events such as *Shaking head*, social behaviours such as *Performing allo-grooming*, and labels that are close to locomotion modes tied to body plan (*Flying*). They also span about 850 species across very different taxa. The paper also says that rare-word names hurt likelihood scoring (Sec. 5.3), but does not test this.
**Why it matters**: A practitioner needs to know whether the model recognises behaviours, or recognises taxa and scenes that correlate with behaviours (for example, "Flying" equals bird in the sky). The second would not transfer to a single-species study. Breakdowns are also how ecologists judge whether a tool fits their ethogram.
**Suggestion**: Add a compact figure or supplementary table: per-behaviour AP gain (hybrid minus zero-shot) grouped by a coarse behaviour category (locomotion / feeding / social / maintenance / posture) and by animal class (mammal / bird / fish / reptile / amphibian / insect) where Animal Kingdom metadata allows. List the 5 best and 5 worst behaviours. This uses existing predictions and should not need new training runs.
**Severity**: Minor-to-Major (Minor for a workshop)

### W5: Ranking metrics without operating points or calibration
**Problem**: Only AP metrics are reported. The heads output raw logits (Sec. 3.2). No threshold, calibration or precision at a fixed recall is discussed.
**Why it matters**: Monitoring pipelines need a yes/no decision per clip, for example "flag all clips with aggression for review". They also need to know the false-positive load a human reviewer must handle. A per-class mAP of 51.5 does not tell an ecologist whether the tool reduces manual annotation effort.
**Suggestion**: Add one sentence or a small supplementary analysis: precision at 90% recall (or recall at 90% precision) for head, middle and tail, or the fraction of clips a reviewer would need to check to recover 90% of positives. Mention calibration (e.g., ECE) as future work if space is tight.
**Severity**: Minor

### W6: Thin ethics and data-provenance statement
**Problem**: The ethics statement says only that no animals were involved. It does not cover: (i) where and under what licence the Animal Kingdom and MammalNet videos come from (largely online platforms; the authors downloaded MammalNet source videos themselves, Sec. 4); (ii) possible misuse of automated behaviour recognition, such as locating vulnerable or trafficked species from behaviour-rich footage, or welfare audits that rely on a model with known tail weakness; (iii) the energy cost of 16 h LoRA runs and of 4B-model inference at monitoring scale.
**Why it matters**: CV-for-animals workshops increasingly expect this. False negatives on rare welfare-relevant behaviours (tail AP 45–51) could lead to false reassurance in welfare monitoring.
**Suggestion**: Expand the statement by 3–4 sentences covering video provenance and licence for redistributed MammalNet clip lists, the intended-use caveat (decision support with human review, not autonomous welfare or enforcement decisions), and an approximate energy or GPU-hour figure.
**Severity**: Minor

---

## Detailed Comments

### Assumption Audit
- **Explicit assumptions**: The 140 official names are used "unedited" as candidates (Sec. 3.2). This assumes the label strings carry the behaviour's meaning. Ethogram definitions are usually operational ("nose-to-body contact sustained > 2 s"), not one- or two-word names. Feeding the model short definitions instead of names is an obvious test. The negative result with long guides (Sec. 6) concerns trained heads with 6K–16K tokens, not short definitions zero-shot.
- **Implicit assumptions**: (1) That clip-level, multi-animal labels are the right unit. Ecology usually needs individual-level, time-resolved behaviour (durations, frequencies, sequences; Altmann 1974). Please acknowledge that clip-level multi-label recognition is a screening step, not a full ethogram scoring. (2) That a higher per-class mAP on Animal Kingdom means "a strong recogniser" (contribution 1) in general. The paper's own shift analysis argues against reading absolute numbers outside the benchmark. (3) That the backbone's language priors are neutral. LLM priors about animals may reflect anthropocentric or human-text frequency biases, for example favouring behaviours of charismatic mammals.
- **Paradigmatic assumptions**: These follow the benchmark-leaderboard paradigm: aggregate AP on a fixed split. This is standard in CV and suitable for the venue. The ecological view adds reliability, operating point and transfer, and the paper already partly supplies these. Strengthening them would set this paper apart from typical leaderboard papers.

### Cross-Disciplinary Connections
- **Parallel research**: Behaviour recognition in wild primates from field video (Bain et al. 2021, *Science Advances*). The PanAf20K camera-trap behaviour dataset (Brookes et al. 2024, *IJCV*). Computational ethology frameworks (Anderson & Perona 2014, *Neuron*). Each shows how the community judges tools: per-behaviour reliability and transfer across sites.
- **Borrowing opportunities**: Observer-reliability statistics (Cohen's κ, intra-observer agreement) for the name-order issue (W2). Sampling-method concepts (focal vs. scan sampling) to place clip-level labels in context.
- **Methodological borrowing**: Out-of-location or out-of-source evaluation as standard in camera-trap ML. Label-efficiency curves (performance vs. number of labelled clips per behaviour) would tell a practitioner how much annotation their own ethogram needs. The cached-state setup makes this almost free to compute. I would value this more than further benchmark points.

### Practical Impact
- **Real-world application**: The frozen-head recipe with fast retraining is appealing for groups who revise ethograms often, once the cache exists. The negative open-vocabulary result implies new behaviours still need labelled examples. Please say this explicitly for practitioners.
- **Implementation feasibility**: Inference needs a 48 GB-class GPU (generative path OOM on 29 long clips; peak 34 GB for LoRA training). Many field groups use consumer GPUs or the cloud. Please state the minimum memory for frozen-head inference and whether quantisation is possible.
- **Stakeholders**: Field ecologists, welfare auditors (zoos, farms) and conservation managers are the end users. One sentence on the intended use (triage and screening with human review) would help.

### Broader Implications
- **Ethical dimensions**: See W6.
- **Social impact**: Lowering the cost of behaviour annotation may widen access. However, dependence on large proprietary-scale backbones and 48 GB GPUs may favour well-resourced labs. A note on smaller backbones (e.g., 0.8B–2B variants, if they exist) as future work would address this.
- **Future directions**: (1) Evaluation across sources and sites (camera trap, drone, zoo CCTV). (2) Label-efficiency curves. (3) Temporal localisation of behaviours within longer recordings, which VideoJev's grounding training might support, connecting to time-budget estimation. (4) Short operational behaviour definitions as candidates.

### Title & Abstract
- "Cheap Adaptation" should be qualified (W1). The abstract is dense but accurate. Consider adding "on curated footage" or similar when contrasting against 30.6.

### Introduction
- The first sentence of Sec. 1 claims relevance to ecology, conservation and welfare monitoring without a citation. Add 1–2 references (e.g., Tuia et al. 2022, *Nature Communications*; Anderson & Perona 2014).

### Discussion / Limitations
- Sec. 6 is good. Add a "Deployment" paragraph covering W1–W3 in 4–5 sentences. This can replace part of the long "Test-time context" paragraph if space is short.

### Conclusion
- "The next steps are the backbone control, a trained generative baseline and longer backbone adaptation" lists only ML next steps. Add evaluation transfer to field footage.

---

## Cross-Disciplinary Reading Recommendations
- **Beery, Van Horn & Perona (2018)**, "Recognition in Terra Incognita," ECCV. Shows that camera-trap models degrade sharply at unseen locations. This is a direct analogue of the split shift and the strongest framing for Sec. 5.4.
- **Bain et al. (2021)**, "Automated audiovisual behavior recognition in wild primates," *Science Advances*. A field-deployed behaviour recogniser, with evaluation choices ecologists trust.
- **Brookes et al. (2024)**, "PanAf20K: A Large Video Dataset for Wild Ape Detection and Behaviour Recognition," *IJCV*. Real camera-trap behaviour labels; a natural transfer test.
- **Anderson & Perona (2014)**, "Toward a science of computational ethology," *Neuron*; and **Martin & Bateson (2007)**, *Measuring Behaviour* (3rd ed.). Behavioural measurement, units, and observer reliability.
- **Tuia et al. (2022)**, "Perspectives in machine learning for wildlife conservation," *Nature Communications*. Motivates the problem and covers deployment constraints.

---

## Questions for Authors
1. What is the total GPU-hour cost (cache construction plus inference) to apply the frozen hybrid to, say, 10,000 new 4-second clips, and what is the minimum GPU memory needed? How does that compare with X3D?
2. After LoRA, how often does the top-1 behaviour agree between two random name orders? Is single-order inference then good enough for deployment?
3. Does the domain probe separating train and test correlate with any measurable clip attribute (taxon, clip length, resolution, source)? If the shift is taxon-driven, does the hybrid's gain hold within a single taxon?
4. How does the hybrid head perform with 10, 50 or 100 labelled clips per behaviour? This decides whether a field team with its own ethogram can use the method.

---

## Minor Issues

### Language / Clarity
- Sec. 4 "Data": "a random subset ... determined by which source videos we downloaded" is self-contradictory. If availability determined it, it is not random. Say "an availability-determined subset" and note any possible bias (e.g., older or removed videos).
- Table 2 caption says 666 MammalNet clips scored by both models; Sec. 4 says 695. A half-sentence linking the two (29 OOM clips) would help readers.
- Sec. 3.2: "8 fps for clips shorter than 10 s" — please state the resulting token count or memory per clip. It drives deployment cost.

### Citation Format
- Add citations for the ecological motivation (Sec. 1, para. 1).
- EthoCLIP is mentioned in Sec. 6 without a citation. Cite it, even as a preprint.

### Figures and Tables
- A figure showing per-behaviour AP gains by behaviour category or taxon (W4) would make the paper much more useful to the CV4Animals audience. Currently there are no figures at all.
- Table 1: consider adding a "s/clip" or "GPU memory" column, at least for the rows the authors ran.

### Statements
- The `\todo{adapt to the venue's AI-use policy}` marker must be removed before submission.

---

## Dimension Scores

| Dimension | Score (0-100) | Descriptor | Notes |
|-----------|--------------|------------|-------|
| Originality (20%) | 72 | Adequate–Strong | First adaptation of a candidate-scoring video LLM to multi-label animal behaviour. The pitfalls are a useful, original side contribution. |
| Methodological Rigor (25%) | 75 | Strong | Controlled comparisons and bootstrap CIs. Single-seed LoRA, single benchmark for training. (Detailed checks left to R1.) |
| Evidence Sufficiency (25%) | 68 | Adequate | Strong evidence on the benchmark. Weak evidence on transfer, behaviour-type breakdowns and operating points. |
| Argument Coherence (15%) | 78 | Strong | Claims are carefully bounded (e.g., "we do not claim state of the art"). The "cheap" framing is the main overreach. |
| Writing Quality (15%) | 80 | Strong | Clear, compact and honest. Dense in places. No figures. |
| Significance & Impact (R3 focus) | 66 | Adequate | High value for benchmark hygiene. Practical value for monitoring not yet demonstrated or discussed. |
| **Weighted Average (core five)** | **74** | **Minor Revision** | |

**Overall score: 74/100. Recommendation: Minor Revision.**
