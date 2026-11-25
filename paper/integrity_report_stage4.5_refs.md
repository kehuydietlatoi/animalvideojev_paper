# Academic Integrity Verification Report: References Part

Manuscript: `paper/main.tex` (revision 1) with `paper/references.bib` (23 entries)
Agent: integrity_verification_agent, ARS Stage 4.5, FINAL-CHECK (Mode 2)
Run date: 2026-11-24
Scope of this report: Phase A (all 23 references, verified from scratch), Phase B (all 45 `\cite` instances, plus the specific claims the caller listed), Phase D (originality spot check). Phases C, C3, C4 and E are outside this references part and are not reported here.
Independence: the `%` provenance comments in `references.bib` were not used as evidence. Every entry was re-checked against an external source in this run.

## Verification Mode
Final Verification (Mode 2, Stage 4.5), references part.

## Verdict
**FAIL**: 0 SERIOUS, 1 MEDIUM, 3 MINOR.

The only blocking item is IL-MEDIUM-1, a misattributed method name in one sentence. It takes a one-line fix. Every reference exists, and no reference is NOT_FOUND or a mashup.

## Verification Summary

| Category | Total | Passed | Issues |
|----------|-------|--------|--------|
| Reference Existence (A1) | 23 | 23 | 0 |
| Bibliographic Accuracy (A2) | 23 | 21 | 2 MINOR (IL-MINOR-1, IL-MINOR-2) |
| Ghost Citations (A3) | -- | -- | 0 orphan / 0 dangling |
| Citation Context Accuracy (B1) | 45 `\cite` instances (100%) on 37 source lines | 43 | 1 MEDIUM (IL-MEDIUM-1), 1 MINOR (IL-MINOR-3) |
| Caller-specified claims (B, targeted) | 11 claim groups | 11 | 0 |
| Citation Format Consistency (B2) | 23 | 23 | none blocking (see note) |
| Originality Check (D1) | 20 of about 36 paragraphs (56%) | 20 | 0 CLOSE_MATCH / 0 VERBATIM |
| Self-Plagiarism (D2) | not run: anonymous submission, no author names given | -- | -- |

## Phase A: Reference Verification (all 23)

A0: a Semantic Scholar batch call (`/graph/v1/paper/batch`) returned all 20 arXiv- and DOI-keyed records. In the table below, "S2" means a match from that call. The DBLP API refused automated access (bot-check page), so it was not used. Main sources: the arXiv export API (`export.arxiv.org/api/query`), the Crossref API (`api.crossref.org/works/<DOI>`), CVF Open Access pages, the iclr.cc, neurips.cc and cvpr.thecvf.com virtual pages, the ACL Anthology, SpringerLink, the Hugging Face model card, and the authors' GitHub repositories.

| # | Key | Verdict | Evidence (URL or query → what it confirmed) |
|---|-----|---------|------------------------------------------|
| 1 | zhu2026videojev | VERIFIED | arXiv API id 2610.18615 → title exact; 18 authors in the same order as the bib (Zhu Y., Zeng X., Si Q., Yang C., Li Y., Qin L., Zhou J., Yao D., Zhang J., Qin C., Zhang Z., Yang Y., Xu Y., Zhang T., Guo H., Wang J., Duan N., Wang L.); submitted 2026-10-13. S2 agrees (18 authors). |
| 2 | ng2022animal | VERIFIED | arXiv 2204.08129 ("Accepted by CVPR2022 (Oral)"); Crossref 10.1109/CVPR52688.2022.01844 → CVPR 2022, pp. 19001–19012, 6 authors in bib order, title exact. |
| 3 | chen2023mammalnet | VERIFIED | arXiv 2306.00576 ("CVPR 2023 proceeding"); Crossref 10.1109/CVPR52729.2023.01254 → CVPR 2023, pp. 13052–13061, 8 authors in bib order. |
| 4 | mondal2023msqnet | VERIFIED | arXiv 2307.10763 (published at ICCVW 2023); Crossref 10.1109/ICCVW60793.2023.00086 → ICCVW 2023, pp. 784–794, 5 authors in bib order. The DOI in the bib resolves to this paper. |
| 5 | zhong2025animalmotionclip | VERIFIED | arXiv 2505.00569, submitted 2025-04-30; 5 authors (Zhong, del-Blanco, Berjón, Jaureguizar, García); comment: "Accepted for the poster session at the CV4Animals workshop … CVPR 2024". This matches the bib's arXiv year and note. Title capitalisation differs only by title-casing. |
| 6 | artemis2025 | VERIFIED | Crossref 10.1007/s13042-025-02602-3 → Int. J. Mach. Learn. & Cybern., **vol 16, issue 9, pp. 5877–5892**, 2025, 4 authors in bib order. The BibTeX in the authors' README (github.com/edofazza/ARTEMIS) matches. Volume 16 confirmed. |
| 7 | jing2024animalbench | VERIFIED | neurips.cc/virtual/2024/poster/96080 → "NeurIPS Poster Animal-Bench: …", NeurIPS 2024, 7 authors in bib order (Jing, Zhang, Liang, Li, He, Ma, Guo). github.com/PRIS-CV/Animal-Bench README confirms the title. |
| 8 | cai2025hiprobe | VERIFIED | arXiv 2507.17394 ("Accepted by ACM MM 2025"); Crossref 10.1145/3746027.3755575 → Proc. 33rd ACM MM, pp. 592–601, 4 authors in bib order. |
| 9 | hu2022lora | VERIFIED | arXiv 2106.09685, 8 authors in bib order; iclr.cc/virtual/2022/poster/6319 → "ICLR Poster LoRA: …", ICLR 2022. (S2 lists year 2021, which is the arXiv year.) |
| 10 | benbaruch2021asl | VERIFIED with MINOR note (IL-MINOR-1) | arXiv 2009.14119 ("Accepted to ICCV 2021"); author order Ben-Baruch, Ridnik, …, which the bib follows. However, the ICCV 2021 version cited by the bib (CVF Open Access page Ridnik_Asymmetric_Loss…_ICCV_2021; Crossref 10.1109/ICCV48922.2021.00015, pp. 82–91) lists **Ridnik first and Ben-Baruch second**. The authors' own README BibTeX (github.com/Alibaba-MIIL/ASL) also uses Ben-Baruch first, but as an arXiv `@misc` entry. |
| 11 | carreira2017i3d | VERIFIED | arXiv 1705.07750; openaccess.thecvf.com/content_cvpr_2017/…/Carreira_Quo_Vadis_Action_CVPR_2017_paper.html → CVPR 2017, authors Carreira and Zisserman, title exact. |
| 12 | feichtenhofer2019slowfast | VERIFIED | arXiv 1812.03982; CVF ICCV 2019 page; Crossref 10.1109/ICCV.2019.00630 → ICCV 2019, pp. 6201–6210, 4 authors in bib order. |
| 13 | feichtenhofer2020x3d | VERIFIED | arXiv 2004.04730 ("CVPR 2020 (Oral)"); CVF CVPR 2020 page → sole author Feichtenhofer, title exact. |
| 14 | tan2020eql | VERIFIED | arXiv 2003.05176 ("CVPR 2020"); CVF CVPR 2020 page → 7 authors in bib order, title exact. |
| 15 | qwen35 | VERIFIED | huggingface.co/Qwen/Qwen3.5-4B README.md → the BibTeX block `@misc{qwen3.5, title={{Qwen3.5}: Towards Native Multimodal Agents}, author={{Qwen Team}}, month={February}, year={2026}, url={https://qwen.ai/blog?id=qwen3.5}}` matches the bib field for field. A WebSearch confirmed the same title in the Alibaba Cloud blog repost. Note: the VideoJev paper's reference [33] gives a different title for this blog ("Accelerating Productivity with Native Multimodal Agents"). The bib follows the vendor's own model card, which is the more authoritative source. No issue raised. |
| 16 | jing2026ethoclip | VERIFIED | cvpr.thecvf.com/virtual/2026/poster/40043 → "CVPR Poster EthoCLIP: …", 6 authors in bib order (Jing, Wu, Yang, Liang, Zhu, Ma). The CVF Open Access PDF (…/CVPR2026/papers/Jing_EthoCLIP_…_CVPR_2026_paper.pdf) shows the same title and authors. |
| 17 | kim2024videoicl | VERIFIED with MINOR note (IL-MINOR-2) | arXiv 2412.02186 → title and 5 authors match. The paper is also **published at CVPR 2025**: CVF Open Access page Kim_VideoICL_…_CVPR_2025_paper.html and Crossref 10.1109/CVPR52734.2025.00313 (pp. 3295–3305). The bib still cites it as an arXiv preprint (2024). |
| 18 | gupta2024ovmlvc | VERIFIED | arXiv 2407.09073 ("Accepted at ECCV 2024"); 8 authors in bib order; S2 venue ECCV 2024. |
| 19 | zheng2024mcq | VERIFIED | arXiv 2309.03882 ("ICLR 2024 Spotlight"); 5 authors in bib order; S2 venue ICLR. |
| 20 | zhang2024vlmclassify | VERIFIED | arXiv 2405.18415 ("Published at NeurIPS 2024"); 7 authors in bib order; S2 venue NeurIPS 2024. |
| 21 | holtzman2021surface | VERIFIED | arXiv 2104.08315; aclanthology.org/2021.emnlp-main.564 → title exact; Crossref 10.18653/v1/2021.emnlp-main.564 → Proc. EMNLP 2021, pp. 7038–7051, 5 authors in bib order. |
| 22 | perrett2023useyourhead | VERIFIED | arXiv 2304.01143 ("CVPR 2023"); CVF CVPR 2023 page; S2 DOI 10.1109/CVPR52729.2023.00239; 5 authors in bib order. |
| 23 | beery2018terra | VERIFIED | arXiv 1807.04975 ("Accepted to ECCV 2018"); CVF ECCV 2018 page; Crossref 10.1007/978-3-030-01270-0_28 → LNCS ECCV 2018, pp. 472–489, authors Beery, Van Horn, Perona. |

Cross-check of similar references (Anti-Hallucination rule 4): two Jing et al. entries (Animal-Bench, NeurIPS 2024; EthoCLIP, CVPR 2026) and two Feichtenhofer entries (SlowFast, X3D). Each was confirmed as a separate publication with its own author list. No mashups found.

### A3. Ghost citations
All 23 bib keys are cited in main.tex, and every cited key is in the bib. There are 0 orphans and 0 dangling citations.

## Phase B: Citation Context Verification (100%)

### B1. Caller-specified claims

| Claim in manuscript | Source checked | Result |
|---|---|---|
| MSQNet's released code computes micro-AP (§2, §5.4, Tab. 1 note) | raw.githubusercontent.com/mondalanindya/MSQNet/main/multi-label-action-main/main.py, lines 104–107: `if dataset_key in ['animalkingdom','charades']: … MultilabelAveragePrecision(num_labels=num_classes, average='micro')` | VERIFIED. The quoted call string is exact. |
| ARTEMIS's released training code computes micro-AP | github.com/edofazza/ARTEMIS artemis_code/main.py line 68 `MultilabelAveragePrecision(…, average='micro')`. The ensemble code that produced the reported 79.82 also uses micro: ensemble/ensemble.py line 12 and ensemble/reinforcement_dynamic.py lines 22 and 117. | VERIFIED |
| AK's released evaluation code averages per-class AP | github.com/sutdcv/Animal-Kingdom Animal_Kingdom/action_recognition/README_action_recognition.md, "Evaluation Metric": points to SlowFast `get_map`. The code drops all-zero columns, then `average_precision_score(labels, preds, average=None)` followed by `np.mean(aps)`. | VERIFIED. This also supports the manuscript's "averaged over behaviours with at least one positive". |
| AK Table 2 numbers (I3D CE 16.48/46.39/20.68/12.28; SlowFast CE 20.46/54.52/27.68/15.07; X3D CE 25.25/60.33/36.19/18.83; X3D EQL 30.55/63.33/38.62/25.09) | arXiv 2204.08129 PDF, Table 2 ("Results of action recognition", columns overall/head/middle/tail), read via `pdftotext -raw` | VERIFIED, all 16 values exact. The manuscript's one-decimal roundings (16.5/46.4/20.7/12.3, 20.5/54.5/27.7/15.1, 25.3/60.3/36.2/18.8, 30.6/63.3/38.6/25.1) are correct. X3D+EQL 30.55 is the best overall value in Table 2 (next is X3D+LDAM-DRW 30.54), so "best 30.6" is correct. |
| AK head/middle/tail = 17 (>500), 29 (100–500), 94 (<100) | Same PDF, §3: "head segment (17 action classes that have more than 500 samples each), the middle segment (29 action classes that have 100 to 500 samples each), and the tail segment (94 action classes that have fewer than 100 samples each)" | VERIFIED |
| AK "about 30K clips of more than 850 species, 140 behaviour labels" | Same PDF: "30K video sequences for the fine-grained multi-label action recognition", "30,100 video clips", "over 850 species", "140 action classes" | VERIFIED |
| MammalNet 3,841 test clips; 12 behaviours; top-1 accuracy | arXiv 2306.00576 PDF: "14,554 training, 1,638 validation, and 3,841 testing videos"; "12 common high-level mammal behaviors"; tables report "Per-class Top-1 accuracy" | VERIFIED |
| MSQNet 73.10 | arXiv 2307.10763, Table 1: "MSQNet TS K400 Yes 73.10" (Animal Kingdom column) | VERIFIED |
| AnimalMotionCLIP 74.63; no averaging stated; lists MSQNet 73.1 next to per-class baselines | arXiv 2505.00569, Table 1: I3D 16.48, SlowFast 20.46, X3D 25.25, Category-CLIP 55.36, MSQNet 55.59, MSQNet + pre-training 73.10, AnimalMotionCLIP 74.63. The text gives only the generic AP formula, mAP = Σn (Rn − Rn−1) Pn, with no per-class or micro statement. | VERIFIED |
| ARTEMIS 79.82 | link.springer.com/article/10.1007/s13042-025-02602-3 abstract: "achieves a new state-of-the-art mAP of 79.82"; body text: "GA-based weighted ensemble … reaching a best score of 79.82 mAP" | VERIFIED |
| Animal-Bench: 8 models, 13 tasks, 819 species | github.com/PRIS-CV/Animal-Bench README (the paper abstract): "13 tasks … 7 major animal categories and 819 species … We evaluated 8 current multimodal video models" | VERIFIED |
| Zhang et al.: generative VLMs classify worse than contrastive models, yet class information is linearly decodable from their hidden states | arXiv 2405.18415 abstract ("significantly underperform CLIP"; "critical information … is encoded in the VLM's latent space"). §3, feature probing: "train a simple linear classifier on top of these frozen feature representations … information … is largely preserved … LLaVA1.5-7B on ImageNet is 77.1%" | VERIFIED |
| VideoJev: Qwen3.5-4B base; final MLP and output head removed; vision encoder and merger frozen; language model further trained; two 512-d projections, ℓ2 norm, fixed scale 10, learned scalar bias; `<\|option_end\|>` / `<\|decide\|>` | arXiv 2610.18615 PDF §2.1: "we remove the final MLP and replace the language-model output head with a candidate scorer … Separate linear projections map their hidden states to 512 dimensions and normalize them to unit length … with fixed scale 10 and learned scalar bias b". §3: "We instantiate VideoJev with Qwen3.5-4B …"; "Stage two trains the language backbone …"; "The visual encoder and merger remain frozen throughout." | VERIFIED |
| VideoJev: "direct readout outperforms autoregressive answering on the same data" | arXiv 2610.18615, Table 3 and the text before it: "we fine-tune an ordinary Qwen3.5-4B autoregressive model on exactly the same post-training data … VideoJev improves mean grounding and QA scores by 1.3 and 1.9 points" | VERIFIED |
| VideoJev "trained for temporal grounding and multiple-choice QA; not evaluated on action recognition; listed training data include no animal-behaviour dataset" | arXiv 2610.18615: evaluation is 3 grounding plus 4 Video QA benchmarks. Training data are TimeLens-100K, TimeLens2-93K and an internal MCQ corpus (gaming, sports, cooking, music and dance, outdoor activities, crafts). "Future Work" names action recognition as a task not yet covered. | VERIFIED. The claim is literally accurate. The internal corpus is only described, not listed, which the manuscript's word "listed" correctly hedges. |

### B1. Remaining citation instances

| Location | Citation | Supports the sentence? |
|---|---|---|
| §1 ¶2 "mixes how plausible a name is as text with how well it fits the video" | holtzman2021surface | Yes. The paper's surface-form competition and its domain-conditional PMI address exactly this confound. |
| §2 ¶1 "Long-tailed video recognition has since been studied more broadly" | perrett2023useyourhead | Yes (abstract: investigation of long-tail video recognition, new benchmarks). |
| §2 ¶1 EthoCLIP "pretrains a video-language model on a large animal-behaviour corpus built partly from existing datasets; we found no result … on the official AK action split" | jing2026ethoclip | Yes. The CVF paper PDF says AnimalBand has 74,671 videos and "integrates data from five large-scale" datasets, with Animal Kingdom among them. Transfer evaluation covers only Panda, SheepActivity and ChimpACT. A text search of the PDF finds Animal Kingdom only as a data source (dataset table), with no AK action-split result. |
| §2 ¶2 VideoICL "adapts video LLMs to OOD domains by in-context learning without training" | kim2024videoicl | Yes (abstract: video ICL framework for OOD tasks, as an alternative to fine-tuning). |
| §2 ¶3 VideoJev "trains a candidate scorer on Qwen3.5 backbones" | zhu2026videojev, qwen35 | Mostly. See IL-MINOR-3: the second backbone is Qwen3.6-35B-A3B. |
| §2 ¶3 HiProbe-VAD "probes hidden states of tuning-free multimodal LLMs for anomaly detection" | cai2025hiprobe | Yes (abstract: Dynamic Layer Saliency Probing of intermediate hidden states, no fine-tuning). |
| §2 ¶3 "open-vocabulary multi-label video classifiers score label-text queries against video features" | gupta2024ovmlvc | Yes (abstract: adapts CLIP with LLM-prompted text-encoder label embeddings for open-vocabulary multi-label video classification). |
| §2 ¶3 and §3.2 "sensitive to option order and position" / "Scores depend on the order in which names are listed" | zheng2024mcq | Yes (abstract: "vulnerable to option position changes"). In §3.2 the citation is background to the authors' own measurement, which is appropriate. |
| §3.1, §3.5 Qwen3.5-4B | qwen35 | Yes (model card). |
| §3.3 Linear head with ASL | benbaruch2021asl | Yes. |
| §1, §3.4 LoRA | hu2022lora | Yes. |
| §3.5 "Content-free calibration subtracts a per-name prior" | holtzman2021surface | **No, misattributed. See IL-MEDIUM-1.** |
| §4 MammalNet subset of 3,841 test clips | chen2023mammalnet | Yes (verified above). |
| §4 head/middle/tail definitions | ng2022animal | Yes (verified above). |
| Tab. 1 literature rows | carreira2017i3d, feichtenhofer2019slowfast, feichtenhofer2020x3d, tan2020eql, ng2022animal, mondal2023msqnet, zhong2025animalmotionclip, artemis2025 | Yes. All numbers verified above. |
| §5.4 "gap that also separates curated benchmarks from new camera locations in camera-trap work" | beery2018terra | Yes (abstract: "generalization to new locations is poor, especially for classification systems"). The manuscript conditions the sentence on "If the shift explanation holds", so it is not overclaimed. |

### B2. Format consistency
`plain` style, consistent BibTeX fields. Some conference entries lack pages and DOI (e.g., AK, MammalNet, I3D, SlowFast, HiProbe). That is normal for CVPR-style bibliographies and not an Incomplete-Hallucination signal, because every entry was positively matched. Main.tex says the bib style will be switched to the CVPR kit before submission. No issue raised.

## Phase D: Originality Verification Results

Sampled 20 of about 36 body paragraphs (56%, at least 50% as required). The sample covers every section: abstract; introduction ¶1–3; related work ¶1–3; method §3.1, §3.2, §3.3 (cache, hybrid), §3.5; setup (data); results §5.1, §5.2, §5.3, §5.4 (metrics, validation split); limitations (open vocabulary, test-time context); conclusion. Because this is a revised draft, all three related-work paragraphs, which were revised in revision 1, were included.

| Grade | Paragraph Count | Proportion |
|-------|----------------|-----------|
| ORIGINAL | 19 | 95% |
| COMMON_KNOWLEDGE | 0 | 0% |
| PARAPHRASE | 1 | 5% |
| CLOSE_MATCH | 0 | 0% |
| VERBATIM | 0 | 0% |

The one PARAPHRASE is §3.1, "VideoJev in brief". It describes VideoJev's architecture, cites the source, and is reworded rather than copied: "Two linear maps project them to 512 dimensions, and after ℓ2 normalisation …" against the source's "Separate linear projections map their hidden states to 512 dimensions and normalize them to unit length". This is acceptable cited paraphrase. The audit trail is below.

## Issue List (Sorted by Severity)

### SERIOUS (Must Fix)
None.

### MEDIUM (Must Fix)
| ID | # | Category | Location | Issue Description | Correct Information | Source |
|----|---|----------|----------|------------------|--------------------|----|
| IL-MEDIUM-1 | 1 | Citation context (B1) | §3.5 Generative baseline: "Content-free calibration~\cite{holtzman2021surface} subtracts a per-name prior …" | The method named, "content-free calibration", comes from Zhao et al. (2021), who calibrate with "content-free inputs" (contextual calibration). Holtzman et al. propose a different method, Domain Conditional PMI (PMI_DC). They discuss Zhao's contextual calibration only as a baseline they compare against. The substantive point holds for both methods: each removes a per-answer prior, so it changes only micro-AP and top-1, not per-class AP. But the method label is attributed to the wrong paper. | Either (a) rename it to match the cited work, e.g. "Domain-conditional PMI scoring~\cite{holtzman2021surface} subtracts a per-name prior …", or (b) keep the name and cite the originator: Zhao, T. Z., Wallace, E., Feng, S., Klein, D., & Singh, S. (2021). Calibrate Before Use: Improving Few-Shot Performance of Language Models. ICML 2021 (arXiv 2102.09690, existence verified in this run). Optionally cite both. | aclanthology.org/2021.emnlp-main.564.pdf (lines on "Contextual Calibration … Zhao et al. (2021) … 'content free inputs'"); export.arxiv.org/api/query?id_list=2102.09690 |

### MINOR (Recommended Fix)
| ID | # | Category | Location | Issue Description | Suggestion |
|----|---|----------|----------|------------------|----|
| IL-MINOR-1 | 1 | Bibliographic (A2) | references.bib `benbaruch2021asl` | The entry cites the ICCV 2021 venue but uses the arXiv author order (Ben-Baruch, Ridnik, …). The ICCV 2021 proceedings version (CVF Open Access; DOI 10.1109/ICCV48922.2021.00015, pp. 82–91) lists Ridnik first and Ben-Baruch second. All seven authors are present; only the order of the first two differs. | Either change to ICCV order (`Ridnik, Tal and Ben-Baruch, Emanuel and …`) and optionally add pages 82–91, or cite it as the arXiv preprint. The key name can stay. |
| IL-MINOR-2 | 2 | Bibliographic (A2) | references.bib `kim2024videoicl` | Cited as "arXiv preprint arXiv:2412.02186, 2024". The paper was published at CVPR 2025 (CVF Open Access; DOI 10.1109/CVPR52734.2025.00313, pp. 3295–3305), with the same title and authors. | Change to `@inproceedings`, booktitle CVPR, year 2025 (the key can stay). |
| IL-MINOR-3 | 3 | Citation context (B1, MINOR_DISTORTION) | §2 ¶3 "VideoJev~\cite{zhu2026videojev} trains a candidate scorer on Qwen3.5 backbones~\cite{qwen35}" | VideoJev is instantiated on Qwen3.5-4B and **Qwen3.6-35B-A3B** (arXiv 2610.18615 §3). "Qwen3.5 backbones" (plural) is slightly inaccurate. The paper only uses the 4B model, which is Qwen3.5. | E.g. "trains a candidate scorer on Qwen3.5-4B and Qwen3.6-35B-A3B backbones" or "on Qwen backbones (we use the Qwen3.5-4B variant~\cite{qwen35})". |

Stage-2.5 comparison (supplementary): the bib comment on `holtzman2021surface` flagged its venue for re-check at 4.5. The venue is now confirmed as EMNLP 2021 (ACL Anthology and Crossref). All other provenance comments agree with this run's independent findings, apart from the three MINOR items above, which those comments do not mention.

## Tool Limitation Disclaimer

> This verification report's originality check (Phase D) uses WebSearch for heuristic comparison and is not professional plagiarism detection software (such as Turnitin / iThenticate). Coverage is limited to publicly searchable literature, with a sampling rate of 56%, and there is a risk of missed detection. These results serve as preliminary screening; it is recommended to use professional plagiarism detection tools for complete duplicate checking before formal submission.

Additional limitations: DBLP refused automated access, and OpenReview returned a browser-verification page. Neither was needed, because every affected item was confirmed through another primary source (iclr.cc, CVF, Crossref, ACL Anthology). No reference is UNVERIFIABLE_ACCESS. Cross-model verification (`ARS_CROSS_MODEL`) was not enabled.

## Verification Audit Trail

### Phase A: tools and queries
1. `GET https://export.arxiv.org/api/query?id_list=2610.18615,2204.08129,2306.00576,2307.10763,2505.00569,2507.17394,2106.09685,2009.14119,1705.07750,1812.03982,2004.04730,2003.05176,2412.02186,2407.09073,2309.03882,2405.18415,2104.08315,2304.01143,1807.04975` → 19 records. The title, full author list, submission date, comment (venue) and DOI were compared field by field with the bib (results in the table above).
2. `POST https://api.semanticscholar.org/graph/v1/paper/batch` (the 19 arXiv IDs plus DOI:10.1007/s13042-025-02602-3) → all 20 matched (S2_VERIFIED). New finding: VideoICL has DOI 10.1109/CVPR52734.2025.00313.
3. `GET https://api.crossref.org/works/{DOI}` for 10.1007/s13042-025-02602-3 (ARTEMIS v16 i9 pp. 5877–5892), 10.1109/CVPR52734.2025.00313 (VideoICL CVPR 2025), 10.1109/ICCVW60793.2023.00086 (MSQNet), 10.18653/v1/2021.emnlp-main.564 (Holtzman, EMNLP 2021), 10.1145/3746027.3755575 (HiProbe, ACM MM 2025), 10.1109/CVPR52688.2022.01844 (AK), 10.1109/CVPR52729.2023.01254 (MammalNet), 10.1109/ICCV48922.2021.00015 (ASL, Ridnik first), 10.1109/ICCV.2019.00630 (SlowFast), 10.1007/978-3-030-01270-0_28 (Terra Incognita, ECCV 2018).
4. CVF Open Access HTML pages (`id="papertitle"` and author line extracted): Carreira_Quo_Vadis_Action_CVPR_2017; Feichtenhofer_SlowFast_…_ICCV_2019; Feichtenhofer_X3D_…_CVPR_2020; Tan_Equalization_Loss_…_CVPR_2020; Ridnik_Asymmetric_Loss_…_ICCV_2021; Beery_Recognition_in_Terra_ECCV_2018; Kim_VideoICL_…_CVPR_2025; Perrett_Use_Your_Head_…_CVPR_2023. Each returned the matching title and authors.
5. `https://iclr.cc/virtual/2022/poster/6319` → "ICLR Poster LoRA: …", ICLR 2022.
6. `https://neurips.cc/virtual/2024/search?query=Animal-Bench` → poster/96080 → title and 7-author JSON-LD list.
7. `https://cvpr.thecvf.com/virtual/2026/poster/40043` → EthoCLIP title, 6 authors, abstract. CVF Open Access CVPR2026 paper PDF fetched (HTTP 200).
8. `https://huggingface.co/Qwen/Qwen3.5-4B/raw/main/README.md` → BibTeX lines 1168–1174. WebSearch `"Qwen3.5" blog qwen.ai "Native Multimodal Agents" title` → alibabacloud.com/blog/qwen3-5-towards-native-multimodal-agents_602894 (same title).
9. `https://raw.githubusercontent.com/Alibaba-MIIL/ASL/main/README.md` → authors' BibTeX (Ben-Baruch first, arXiv `@misc`).
10. `https://raw.githubusercontent.com/edofazza/ARTEMIS/main/README.md` → BibTeX vol 16 no 9 pp. 5877–5892.
11. `https://aclanthology.org/2021.emnlp-main.564/` → title. The PDF header shows "Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pages 7038–7051".
12. DBLP `search/publ/api` → bot-check HTML (not used). OpenReview → browser verification (not used).

### Phase B: source passages read
- MSQNet main.py lines 98–120 (raw GitHub). ARTEMIS main.py, main_ensemble.py, ensemble/*.py (grep for AveragePrecision). AK README_action_recognition.md lines 15–45 (get_map).
- PDFs fetched from arxiv.org/pdf/{id} and converted with pdftotext: 2204.08129 (Table 2 in `-raw` mode; segment definitions in §3; clip and species counts), 2306.00576 (split sizes; 12 behaviours), 2307.10763 (Table 1, 73.10), 2505.00569 (Table 1, Eq. 1, Tables 2–3), 2405.18415 (abstract; §3 probing paragraph), 2610.18615 (abstract; §1; §2.1 architecture; §3 instantiation, training data, frozen modules; Table 3 AR control; §5 Future Work; ref [33]).
- Springer article page 10.1007/s13042-025-02602-3 (abstract and body text containing 79.82).
- EthoCLIP CVF PDF (AnimalBand composition, transfer datasets). The secondary summary at en.papernotes.org was cross-checked against the primary PDF.
- Holtzman EMNLP PDF (grep "content free", "Contextual Calibration", "Zhao") → basis for IL-MEDIUM-1. arXiv API 2102.09690 → Zhao et al. 2021, ICML 2021, 5 authors.
- Abstracts from the arXiv API feed for 2412.02186, 2507.17394, 2407.09073, 2309.03882, 1807.04975, 2304.01143.

### Phase D: queries (each a quoted WebSearch) → result → grade
1. Abstract: "replaces the language-model output head with a scorer that reads one hidden state per candidate name" → no match (topically related head-replacement papers only) → ORIGINAL
2. Intro ¶1: "94 of the 140 behaviours belong to the dataset's tail segment" → no match → ORIGINAL
3. Intro ¶2: "mixes how plausible a name is as text with how well it fits the video" → no match → ORIGINAL
4. Intro ¶3: "We ask what such a model offers an animal-behaviour practitioner when adaptation is cheap" → no match → ORIGINAL
5. Related ¶1: "the MSQNet and ARTEMIS numbers are micro-averaged, unlike the dataset paper's" → no match → ORIGINAL
6. Related ¶2: "We are not aware of work that trains heads or adapters on a video LLM for multi-label recognition" → no match (only related work such as Gupta et al. ECCV 2024) → ORIGINAL
7. Related ¶3 and §3.1: "Two linear maps project them to 512 dimensions" → no web match. Compared directly with the VideoJev PDF §2.1: reworded, with citation → PARAPHRASE
8. §3.2: "Softmax probabilities make co-occurring behaviours compete" → no match → ORIGINAL
9. §3.3 cache: "Recomputing the released head from the cache reproduces the live logits exactly" → no match → ORIGINAL
10. §3.3 hybrid: "so training starts exactly at the zero-shot model" → no match → ORIGINAL
11. §3.5: "compute all 140 scores from one shared prefix by branching the cached key-value and recurrent states" → no match (FastJEV describes a similar technique in different words) → ORIGINAL
12. §4 data: "Animal Kingdom releases no source-video identifiers" → no match → ORIGINAL
13. §5.1: "Most of the trained gain is a per-class linear readout of the frozen" → no match → ORIGINAL
14. §5.2: "must place every behaviour through one projection of its name state" → no match → ORIGINAL
15. §5.3: "the generative model needs a prefix pass plus scoring of every name, even with shared-prefix branching" → no match → ORIGINAL
16. §5.4 metrics: "Micro-AP is dominated by frequent behaviours and hides the long tail" → no match → ORIGINAL
17. §5.4 validation split: "A domain probe cannot tell validation clips from training clips" → no match → ORIGINAL
18. §6 open vocabulary: "Open vocabulary did not survive training" → no match → ORIGINAL
19. §6 test-time context: "heads trained on question-only states do not transfer to states shifted by long context" → no match → ORIGINAL
20. Conclusion: "a video LLM becomes a strong Animal Kingdom recogniser" → no match → ORIGINAL
