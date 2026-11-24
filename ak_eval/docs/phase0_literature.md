# Phase 0 — literature / novelty check (2026-11-20, overnight, web search; not exhaustive)

Method: 7 web searches + 2 page-fetch attempts. Items are at abstract/snippet level unless marked "read".
Verification status is stated per item. Do not cite numbers marked unverified.

## 1. Has anyone applied VideoJev (or candidate-scoring video LLMs) to animal behaviour?
- **No such work found.** VideoJev (arXiv 2610.18615) evaluates grounding + multiple-choice QA; it lists action
  recognition as formulable as a decision over candidates but does not test it. [arxiv.org/abs/2610.18615]
- Video LLMs on animals are evaluated generatively: mouse reaching-task scoring with Gemini 2.5 Pro / Qwen3-VL /
  VideoLLaMA3, no training (bioRxiv 10.64898/2025.12.12.694037); Animal-Bench (NeurIPS 2024) = multiple-choice
  benchmark of 8 video MLLMs; Meow-Omni 1 (arXiv 2605.09152) = feline-ethology MLLM. None uses a scoring head.
- Discriminative hidden-state readout vs generative decoding on the same MLLM exists in other domains (sentiment:
  arXiv 2606.05713; routing: arXiv 2603.24787; video anomaly with frozen InternVL3 + linear scorer). No head-to-head
  on multi-label video action classification found.
→ Novelty of "scoring video-LLM for animal behaviour, head-only, open-vocab" looks intact as of this search.

## 2. Open-vocabulary / unseen-behaviour recognition for animals
- **No Animal Kingdom unseen-*behaviour* protocol found.** AK's own "unseen" setting (CARe, AK paper CVPR 2022) holds
  out *animal species*, not action classes. A pose paper also splits AK by taxonomy.
- ABCLIP (Sustainability 2026, doi 10.3390/su18031612): contrastive model for endangered-animal behaviour; holds out
  2 behaviours ('playing', 'defecating'), 58.0 % accuracy on unseen — small setup, different data.
- Zero-shot behaviour classification with off-the-shelf VLMs on camera-trap ungulates (bioRxiv 2024.04.05.588078).
- EthoCLIP (CVPR 2026, Jing et al.): CLIP-style video-language pretraining on AnimalBand (74,671 videos, Neuro
  Behavior Ontology); transfers to 3 downstream datasets incl. AK. **Numbers unverified** — the CVF PDF refused
  automated fetch (403). Needs a manual download to extract AK numbers/protocol.
→ Our strict unseen-behaviour split on AK (step 12/18) appears to be new; it must be described carefully.
  AK's unseen-species protocol could be added later as a second open-world test.

## 3. Animal Kingdom action-recognition numbers — METRIC WARNING
- **MSQNet (ICCVW 2023, arXiv 2307.10763) — code read:** README "Animal Kingdom | mAP | ... | 73.10%". Its
  `multi-label-action-main/main.py` evaluates AK with
  `MultilabelAveragePrecision(num_labels=num_classes, average='micro')` → the 73.1 is **micro-AP**, not the per-class
  mAP of the official AK code (which the AK paper's I3D 16.5 / SlowFast 20.5 / X3D 25.3 use).
- Mamba-MSQNet (Ecological Informatics 2024) 78.9, ARTEMIS (IJMLC 2025) 79.82, DARTEMIS 77.3, ARTEMIS2 82.4:
  descend from MSQNet's pipeline; **metric not verified** (ARTEMIS behind login). A planning note on GitHub
  (ulassbin/fauna issue #1, now 404) reportedly stated the published ladder is micro-AP.
- Our numbers on val, both metrics (step 15–17 scores):

  | head | per-class mAP | micro-AP |
  |---|---|---|
  | zero-shot VideoJev-4B | 21.1 | 17.4 |
  | A: Jev head | 40.1 | 69.1 |
  | fixed linear head | 61.0 | 69.0 |
  | hybrid (b) | 63.5 | 68.9 |
  | no-norm + wide + residual | 49.1 | 70.3 |

  Zero-shot on test (step 11, 2,802 clips): per-class 19.8, micro 16.8.
→ The earlier statement "our heads are far below 73–82 SOTA" mixed metrics. On micro-AP, frozen-backbone heads are
  ~69–70 on val vs MSQNet 73.1 on test. Micro-AP is dominated by frequent classes, so the head-vs-linear gap
  (all tail) disappears there. **Always report both metrics, labelled.**

## 4. Implications
- Headline comparisons must state the metric; per-class mAP is the official AK metric and the one that shows the
  long-tail story; micro-AP is needed to compare with the MSQNet/ARTEMIS line.
- Next manual checks: EthoCLIP PDF (AK numbers, protocol); ARTEMIS metric; MSQNet paper text (2307.10763).

Sources: arxiv.org/abs/2610.18615 · biorxiv.org/content/10.64898/2025.12.12.694037 · proceedings.neurips.cc (Animal-Bench
2024) · arxiv.org/abs/2605.09152 · arxiv.org/abs/2606.05713 · arxiv.org/html/2603.24787 · doi.org/10.3390/su18031612 ·
biorxiv.org/content/10.1101/2024.04.05.588078 · openaccess.thecvf.com (EthoCLIP CVPR 2026) · arxiv.org/pdf/2204.08129 (AK) ·
github.com/mondalanindya/MSQNet (main.py read) · sciencedirect.com/science/article/pii/S1574954124004977 (Mamba-MSQNet) ·
link.springer.com/article/10.1007/s13042-025-02602-3 (ARTEMIS) · arxiv.org/pdf/2509.08908 (ActionDiff).
