# Research Brief — Stage 1 (quick), Animal-VideoJev paper

**Date**: 2026-11-24 · **Mode**: Quick Research Brief (ARS pipeline Stage 1)
**AI disclosure**: produced with AI-assisted search and page reading. Each item states how it was verified:
`read` = primary text read (arXiv abstract/HTML), `summary` = model-extracted from a truncated page (check PDF before
citing numbers), `blocked` = source refused automated access (needs manual download).

## Executive summary
Question: is the planned framing (cheap adaptation of a frozen candidate-scoring video LLM for multi-label animal
behaviour recognition on Animal Kingdom) still novel, and which literature numbers can the paper compare against?
No work applying VideoJev, or any candidate-scoring video LLM, to animal behaviour or to multi-label action
recognition was found (re-check 2026-11-24). The closest method precedent is hidden-state probing of frozen MLLMs
for video anomaly detection (HiProbe-VAD). The AK literature splits into two incompatible metric lines: the AK
paper's per-class mAP (best 30.55, X3D+EQL) and the MSQNet line (73.10, AnimalMotionCLIP 74.63, ARTEMIS 79.82),
which MSQNet's code shows is micro-AP. ARTEMIS's and EthoCLIP's own texts could not be retrieved, so their metric
and AK protocol remain unverified.

## Research question
> Can a frozen candidate-scoring video LLM, adapted with a small head (and optionally LoRA), serve as a strong
> multi-label animal-behaviour recogniser, and how does it compare with the AK literature under each metric?

Scope: novelty of the method; AK comparison numbers and their metrics; primary bibliographic data for core
citations. Out of scope: a full survey of animal-behaviour methods (Stage 2 related work uses existing notes).

## Key findings

### F1. Novelty intact
VideoJev (Zhu et al., arXiv 2610.18615, 13 Oct 2026) evaluates temporal grounding (Charades-STA, ActivityNet
Captions, QVHighlights) and video QA (LVBench, Video-MME, LongVideoBench, MLVU) only; action recognition appears
only as a QA question type. [read] Video-LLM animal work is benchmark-style and generative: Animal-Bench
(13 tasks, 819 species, 8 video models) [README read; venue/arXiv id not confirmed], K9-Bench (arXiv 2607.02680),
Rodent-Bench (arXiv 2602.18540), mouse reaching-task scoring (bioRxiv 10.64898/2025.12.12.694037). [search snippets]
Closest method: HiProbe-VAD (arXiv 2507.17394, ACM MM 2025) probes hidden states of tuning-free MLLMs for video
anomaly detection. [search snippet] No head-to-head of scoring vs generating for multi-label video recognition found.
**Strength: moderate** (web search, not systematic).

### F2. VideoJev facts used in the method section are confirmed
Backbones Qwen3.5-4B / Qwen3.6-35B-A3B; new tokens `<|option_end|>`, `<|decide|>` initialised from `<|im_end|>`;
two linear projections to 512-d, L2-normalised, s_i = 10·uᵀv_i + b (fixed scale, learned scalar bias); visual
encoder and merger frozen throughout. [read, verbatim] **Strong.**

### F3. Two metric lines on Animal Kingdom — must never be mixed
- AK paper (Ng et al., CVPR 2022): 30.1K clips, 140 classes, head 17 (>500 samples) / middle 29 (100–500) /
  tail 94 (<100) [read]. Per-class mAP table [summary — verify PDF]: CE I3D 16.48 / SlowFast 20.46 / X3D 25.25;
  best X3D+EQL 30.55 (head 63.33 / mid 38.62 / tail 25.09); X3D+LDAM-DRW 30.54.
- MSQNet (Mondal et al., ICCVW 2023): TimeSformer-K400 + multimodal query 73.10; I3D 55.59 [read]. Paper text
  says only "mAP"; its code uses `MultilabelAveragePrecision(average='micro')` [code read 2026-11-20] → micro-AP.
- AnimalMotionCLIP (Zhong et al., CV4Animals @ CVPR 2024; arXiv 2505.00569): 74.63; copies MSQNet's 55.59/73.10
  and the AK paper's 16.48/20.46/25.25 into one table without distinguishing metrics. [read] Metric: "mAP",
  unspecified.
- ARTEMIS (IJMLC 2025): 79.82; DARTEMIS 77.3 [search snippets]. Full text **blocked** (403). Metric unverified.
**Strength: strong** for the AK paper and MSQNet; **emerging** for ARTEMIS.

### F4. EthoCLIP AK numbers unavailable
EthoCLIP (Jing et al., CVPR 2026): AnimalBand pretraining corpus (74,671 videos) lists AK among its source datasets
[search snippet] → possible overlap with AK test clips. Paper and supplement **blocked** (403). **Do not cite
numbers.**

### F5. MammalNet facts
Chen et al., CVPR 2023: 18,346 videos / 539 h, 12 behaviours, random 70/10/20 split (test 3,841), metric top-1
per-example and per-class accuracy. [read] Our MammalNet eval (top-1 + mAP on 695-clip subset) must say it uses a
subset and that mAP is our addition.

## Implications for the draft
1. Main table: two blocks, "per-class mAP (official AK metric)" and "micro-AP (MSQNet-line protocol)". On per-class
   mAP our hybrid head (51.5) and LoRA B (57.9) exceed the AK-paper best (30.55). On micro-AP, LoRA B (77.7) beats
   MSQNet (73.10) and AnimalMotionCLIP (74.63, metric assumed); ARTEMIS (79.82) is listed with "metric unverified".
2. Phrase novelty as "to our knowledge, the first application of a candidate-scoring video LLM to animal behaviour
   recognition", citing HiProbe-VAD as related hidden-state readout work.
3. Cite VideoJev's own scope: action recognition not evaluated there.

## Limitations
- Web search, not systematic; ~10 queries.
- ARTEMIS and EthoCLIP PDFs refused automated access; AK baseline table and MSQNet Table 6 from truncated pages.
- Animal-Bench venue/arXiv id unconfirmed.

## Manual actions for the author
Download and drop into `ak_eval/docs/papers/`: ARTEMIS (Springer IJMLC 2025, doi s13042-025-02602-3, or CNR
repository copy), EthoCLIP paper + supplement (CVPR 2026 open access), AK paper PDF (to confirm Table numbers).

## References
- Ben-Baruch, E., et al. (2021). Asymmetric loss for multi-label classification. ICCV. arXiv:2009.14119
- Chen, J., Hu, M., Coker, D. J., Berumen, M. L., Costelloe, B., Beery, S., Rohrbach, A., & Elhoseiny, M. (2023).
  MammalNet: A large-scale video benchmark for mammal recognition and behavior understanding. CVPR. arXiv:2306.00576
- Mondal, A., Nag, S., Prada, J. M., Zhu, X., & Dutta, A. (2023). Actor-agnostic multi-label action recognition with
  multi-modal query. ICCVW. doi:10.1109/ICCVW60793.2023.00086
- Ng, X. L., Ong, K. E., Zheng, Q., Ni, Y., Yeo, S. Y., & Liu, J. (2022). Animal Kingdom: A large and diverse dataset
  for animal behavior understanding. CVPR. arXiv:2204.08129
- Zhong, E., del-Blanco, C. R., Berjón, D., Jaureguizar, F., & García, N. (2024). AnimalMotionCLIP: Embedding motion
  in CLIP for animal behavior analysis. CV4Animals workshop @ CVPR. arXiv:2505.00569
- Zhu, Y., Zeng, X., Si, Q., et al. (2026). VideoJev: System one model for video understanding and interaction.
  arXiv:2610.18615
- HiProbe-VAD (2025). Video anomaly detection via hidden states probing in tuning-free multimodal LLMs. arXiv:2507.17394
  [authors to fill]
