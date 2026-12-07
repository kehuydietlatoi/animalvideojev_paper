# Citation evidence for `main.tex`

Re-checked on 2026-11-26 against the primary sources. For each reference: what the paper says, where we cite it,
the source, and a quote that supports the claim. Page numbers are PDF pages of the arXiv version unless stated
otherwise. Code links are permalinks to the commit that was checked, so they won't change if the repository does.

**Verdicts:** ✅ supported by the quote shown · ⚠️ supported, with a caveat noted · 🔒 only partly re-checkable today
(source refused automated access); confirm by hand.

---

## 1. The metric question (your point 2)

**What the papers say.** Every follow-up paper calls its Animal Kingdom number "mAP" and says it follows the dataset:

| Paper | Quote (PDF page) |
|---|---|
| Animal Kingdom (Ng et al., CVPR 2022) | "we adopt the mean Average Precision (mAP) as our evaluation metric" (p7) |
| MSQNet (Mondal et al., ICCVW 2023) | "For Animal Kingdom and Charades datasets, we use the mean average precision (mAP) [49] for performance measurement." (p5). Table 1 lists MSQNet 73.10 in the same column as the dataset's CARe baselines X3D 25.25 and I3D 16.48. |
| AnimalMotionCLIP (Zhong et al., 2025) | "Following the guidelines of the Animal Kingdom dataset, the mean average precision (mAP) [18] is used as the evaluation metric, given by mAP = 1/n Σ (Rn − Rn−1) Pn" (p4). That is a generic AP formula; it does not say how AP is averaged over classes. |
| ARTEMIS (Fazzari et al., IJMLC 2025) | Abstract (Springer page): "ARTEMIS achieves a new state-of-the-art mAP of 79.82" |

So your memory is right: **the papers claim the dataset's mAP.**

**What their released code computes.** The dataset's own evaluation code averages AP per class. MSQNet and ARTEMIS
pool all clip–behaviour pairs (micro):

| Code | Line | Averaging |
|---|---|---|
| Animal Kingdom `get_map` ([README L23–L41](https://github.com/sutdcv/Animal-Kingdom/blob/23320fb38a9e4b81adc7dd3f4b19fa32ca69d683/Animal_Kingdom/action_recognition/README_action_recognition.md#L23-L41)) | drops all-zero columns, then `average_precision_score(labels, preds, average=None)`, then the mean | **per class** |
| MSQNet `main.py` ([L104–L107](https://github.com/mondalanindya/MSQNet/blob/645ce784beb6efbc1ae033e3ce28c1853ee39d63/multi-label-action-main/main.py#L104-L107)) | `if dataset_key in ['animalkingdom', 'charades']: ... MultilabelAveragePrecision(num_labels=num_classes, average='micro')`, labelled `'Multilabel Average Precision (mAP)'` | **micro** |
| MSQNet `dist_main.py` ([L118–L119](https://github.com/mondalanindya/MSQNet/blob/645ce784beb6efbc1ae033e3ce28c1853ee39d63/multi-label-action-main/dist_main.py#L118-L119)) | same call (the distributed-training variant) | **micro** |
| ARTEMIS `main.py` ([L66–L68](https://github.com/edofazza/ARTEMIS/blob/450573596869372ef951229e88341f6e9bd91539/artemis_code/main.py#L66-L68)) | `if args.dataset in ['animalkingdom', 'baboonland']: ... average='micro'` | **micro** |
| ARTEMIS ensemble ([ensemble.py L12](https://github.com/edofazza/ARTEMIS/blob/450573596869372ef951229e88341f6e9bd91539/artemis_code/ensemble/ensemble.py#L12), [reinforcement_dynamic.py L22, L117](https://github.com/edofazza/ARTEMIS/blob/450573596869372ef951229e88341f6e9bd91539/artemis_code/ensemble/reinforcement_dynamic.py#L117)) | `MultilabelAveragePrecision(num_labels=140, average='micro')`; this is the ensemble that produces 79.82 | **micro** |

**Conclusion.** The papers *say* mAP, while the code they released *computes* micro-AP. We cannot prove which code
produced the published numbers. Our own heads support the code reading, though: the hybrid gets 51.5 per class but
70.9 micro, the same scale as the published 73–80. The paper now says exactly this (abstract, §2, §5.4): "reported as mAP, but
the released code computes micro-averaged AP". It no longer states micro as a fact about the papers.

---

## 2. Every reference

| # | Key | Where we cite it | Claim in our paper | Evidence (source → quote) | |
|---|---|---|---|---|---|
| 1 | `ng2022animal` | §1, §2, §4, Tab. 1 | 140 behaviours; 94 in the tail (<100 samples); head 17 (>500), middle 29; ~30K clips; >850 species; mAP metric; Table 2 baselines | [arXiv 2204.08129](https://arxiv.org/abs/2204.08129) p5: "we group all the 140 action classes … into the head segment (17 action classes that have more than 500 samples each), the middle segment (29 … 100 to 500 …), and the tail segment (94 action classes that have fewer than 100 samples each)"; p1: "30K video sequences for the fine-grained multi-label action recognition task … 850 species"; p4 table: "30,100" clips, "140" classes; p7: "we adopt the mean Average Precision (mAP)" | ✅ |
| 1b | (Tab. 1 numbers) | Tab. 1 | I3D 16.5/46.4/20.7/12.3; SlowFast 20.5/54.5/27.7/15.1; X3D 25.3/60.3/36.2/18.8; X3D+EQL 30.6/63.3/38.6/25.1; "best 30.6" | p7, Table 2: "I3D 16.48 46.39 20.68 12.28 · SlowFast 20.46 54.52 27.68 15.07 · X3D 25.25 60.33 36.19 18.83 … EQL … X3D 30.55 63.33 38.62 25.09". The next best is X3D+LDAM-DRW at 30.54, so 30.55 is the maximum. | ✅ |
| 2 | `zhu2026videojev` | §1, §2, §3.1, §3.3 | Marker tokens `<\|option_end\|>`/`<\|decide\|>`; final MLP and output head removed; 512-d projections, ℓ2-normalised, scale 10, scalar bias; vision encoder and merger frozen; trained for grounding and MCQ; not evaluated on action recognition; no animal data listed; Qwen3.5-4B and Qwen3.6 backbones; direct readout beats AR on the same data; optimiser recipe | [arXiv 2610.18615](https://arxiv.org/abs/2610.18615) p3: "we remove the final MLP and replace the language-model output head with a candidate scorer. Two new tokens, <\|option_end\|> and <\|decide\|> … Separate linear projections map their hidden states to 512 dimensions and normalize them to unit length … with fixed scale 10 and learned scalar bias b"; p5: "The visual encoder and merger remain frozen throughout"; "We instantiate VideoJev with Qwen3.5-4B and Qwen3.6-35B-A3B"; training data "TimeLens-100K … TimeLens2-93K … internally curated corpus … gaming, sports, cooking, music and dance, outdoor activities, and crafts"; p7: "we fine-tune an ordinary Qwen3.5-4B autoregressive model on exactly the same post-training data as VideoJev"; p12, Future Work: "Beyond temporal grounding and multiple-choice Video QA, tasks such as action recognition … can also"; p6: "AdamW with weight decay 0.01 and gradient clipping at 1.0. Each stage uses 5% warm-up followed by cosine decay to 10% … global batch size of 64 … head learning rate is … 10⁻⁴ during joint adaptation" | ✅ |
| 3 | `qwen35` | §2, §3.1 | Qwen3.5-4B is the base model | [HF model card](https://huggingface.co/Qwen/Qwen3.5-4B), README L1168–1174: `@misc{qwen3.5, title={{Qwen3.5}: Towards Native Multimodal Agents}, author={{Qwen Team}}, month={February}, year={2026}}`. Our bib matches. | ✅ |
| 4 | `mondal2023msqnet` | §2, Tab. 1, §5.4 | 73.1 "mAP"; paper says mAP; code computes micro | p5 Table 1: "MSQNet TS K400 Yes 73.10"; metric quotes and code links in §1 above | ⚠️ paper vs code, see §1 |
| 5 | `zhong2025animalmotionclip` | §2, Tab. 1, §5.4 | 74.6; generic AP formula only; lists MSQNet 73.1 next to per-class baselines | [arXiv 2505.00569](https://arxiv.org/abs/2505.00569) p4, Table 1: "I3D 16.48 · SlowFast 20.46 · X3D 25.25 · Category-CLIP 55.36 · MSQNet 55.59 · MSQNet + pre-training 73.10 · AnimalMotionCLIP (ours) 74.63"; formula quote in §1 | ✅ |
| 6 | `artemis2025` | §2, Tab. 1, §5.4 | 79.8; released code micro | [Springer 10.1007/s13042-025-02602-3](https://link.springer.com/article/10.1007/s13042-025-02602-3) abstract: "Evaluations on the Animal Kingdom dataset, which includes 30,100 clips across 140 action classes, demonstrate that ARTEMIS achieves a new state-of-the-art mAP of 79.82"; code links in §1 | ✅ |
| 7 | `chen2023mammalnet` | §1, §2, §4 | 12 coarse behaviours; top-1 accuracy; 3,841 test clips | [arXiv 2306.00576](https://arxiv.org/abs/2306.00576) p1: "includes 12 common high-level mammal behaviors"; p6: "14,554 training, 1,638 validation, and 3,841 testing videos"; p6 Table 2: "Per-class Top-1 accuracy" | ✅ |
| 8 | `jing2024animalbench` | §2 | 8 models, 13 tasks, 819 species | [GitHub README](https://github.com/PRIS-CV/Animal-Bench) (paper abstract): "Animal-Bench includes 13 tasks … spanning 7 major animal categories and 819 species"; "We evaluated 8 current multimodal video models" | ✅ |
| 9 | `jing2026ethoclip` | §2 | Pretrains on a large animal-behaviour corpus built partly from existing datasets; no result on the official AK action split | [CVPR 2026 poster page](https://cvpr.thecvf.com/virtual/2026/poster/40043), abstract: "we construct AnimalBand, an NBO-consistent dataset integrating 74,671 videos across multiple species and behaviors". The CVF PDF now returns 403/404 to scripts. On 2026-11-24 the PDF was read: AnimalBand "integrates data from five large-scale" datasets including Animal Kingdom, and transfer is evaluated only on Panda, SheepActivity and ChimpACT. | 🔒 download the PDF and check the dataset table and transfer section |
| 10 | `kim2025videoicl` | §2 | Adapts video LLMs to out-of-distribution domains by in-context learning, without training | [arXiv 2412.02186](https://arxiv.org/abs/2412.02186) (CVPR 2025) p1: "performance drops on out-of-distribution (OOD) tasks … Traditional methods like fine-tuning on OOD datasets are impractical due to high computational costs. While In-context learning (ICL) …"; title: "Confidence-based Iterative In-context Learning for Out-of-Distribution Video Understanding" | ✅ |
| 11 | `zhang2024vlmclassify` | §2 | Generative VLMs classify worse than contrastive (CLIP); class information is linearly decodable from hidden states | [arXiv 2405.18415](https://arxiv.org/abs/2405.18415) p1: "VLMs … significantly underperform CLIP on standard image classification benchmarks"; "critical information for image classification is encoded in the VLM's latent space"; p6: "train a simple linear classifier on top of these frozen feature representations" | ✅ |
| 12 | `cai2025hiprobe` | §2 | Probes hidden states of tuning-free multimodal LLMs for anomaly detection | [arXiv 2507.17394](https://arxiv.org/abs/2507.17394) p1: "leverages pre-trained Multimodal Large Language Models (MLLMs) for VAD without requiring fine-tuning … the intermediate hidden states of MLLMs contain information-rich representations"; p2: "Dynamic Layer Saliency Probing (DLSP) module to extract hidden states" | ✅ |
| 13 | `gupta2024ovmlvc` | §2 | Open-vocabulary multi-label video classifiers score label-text queries against video features | [arXiv 2407.09073](https://arxiv.org/abs/2407.09073) abstract: "We formulate this problem as open vocabulary multilabel video classification and propose a method to adapt a pre-trained VLM such as CLIP"; p2: "the pretrained text encoder acts as a 'label encoder' for the class labels, mapping them into the same representation space as the … visual embedding" | ✅ |
| 14 | `zheng2024mcq` | §2, §3.2 | LLMs choosing among options are sensitive to option order and position | [arXiv 2309.03882](https://arxiv.org/abs/2309.03882) p1: "modern LLMs are vulnerable to option position changes in MCQs due to their inherent 'selection bias'" | ✅ |
| 15 | `holtzman2021surface` | §1, §3.5 | Likelihood scoring mixes how plausible a name is as text with how well it fits; domain-conditional PMI subtracts a per-name prior | [arXiv 2104.08315](https://arxiv.org/abs/2104.08315) p1: "surface form competition—wherein different surface forms compete for probability mass"; "scoring choices according to Domain Conditional Pointwise Mutual Information (PMI_DC), which reweighs scores by how much more likely a hypothesis (answer) becomes given a premise (question)". PMI_DC = log P(y\|x) − log P(y\|domain), i.e. it subtracts a per-answer prior. | ✅ |
| 16 | `perrett2023useyourhead` | §2 | Long-tailed video recognition studied more broadly | [arXiv 2304.01143](https://arxiv.org/abs/2304.01143) p1: "This paper presents an investigation into long-tail video recognition … we propose new video benchmarks" | ✅ |
| 17 | `beery2018terra` | §5.4 | Gap between curated benchmarks and new camera locations in camera-trap work | [arXiv 1807.04975](https://arxiv.org/abs/1807.04975) p1: "state-of-the-art algorithms show excellent performance when tested at the same location where they were trained. However, we find that generalization to new locations is poor" | ✅ |
| 18 | `hu2022lora` | §1, §3.4 | LoRA as the adaptation method | Method citation; [arXiv 2106.09685](https://arxiv.org/abs/2106.09685) (ICLR 2022), "LoRA: Low-Rank Adaptation of Large Language Models" | ✅ |
| 19 | `ridnik2021asl` | §3.3 | Asymmetric loss for the linear head | Method citation; ICCV 2021, "Asymmetric Loss For Multi-Label Classification" ([arXiv 2009.14119](https://arxiv.org/abs/2009.14119)) | ✅ |
| 20–23 | `carreira2017i3d`, `feichtenhofer2019slowfast`, `feichtenhofer2020x3d`, `tan2020eql` | §2, Tab. 1 | The architectures and long-tail loss behind the AK baselines | Method citations. AK Table 2 (p7) lists exactly these: "I3D [10] … SlowFast [16] … X3D [15] … EQL [66]" | ✅ |

**Bibliographic details** (title, authors, venue, year) of all 23 entries were checked on 2026-11-24 against arXiv,
Crossref, CVF and the venue pages; see `integrity_report_stage4.5_refs.md`. Nothing changed since.

**Left for you:** #9 EthoCLIP, the only claim that can't be re-checked from a script today. Open the CVF PDF and
confirm (a) that the AnimalBand dataset table lists Animal Kingdom as a source, and (b) that it reports no result on
the official AK action-recognition split.
