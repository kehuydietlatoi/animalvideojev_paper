# Handoff: Animal-VideoJev paper

Context from a planning session (2026-11-18/19). This is my own research paper, not the student project.

## Goal
Adapt **VideoJev** (System One scoring video LLM, MCG-NJU) to **animal behaviour recognition** on **Animal Kingdom (CVPR 2022) action recognition**: 140 classes, multi-label, metric mAP (overall + head/middle/tail).

## Verified facts about VideoJev (arXiv 2610.18615, Oct 2026)
- **Backbones:** Qwen3.5-4B and Qwen3.6-35B-A3B. No other backbones tried.
- **Modification:** removes the final-layer MLP and the LM output head (no text generation). Replaced by a *candidate scorer* (= the "head").
- **New tokens:** `<|option_end|>` (after each candidate) and `<|decide|>` (end of list). Both initialized from `<|im_end|>` embedding.
- **Input layout:** video tokens → task instruction → query → candidates (each ending `<|option_end|>`) → `<|decide|>`.
- **Scorer:** two separate linear projections to 512-d (decide state → `u`, each candidate state → `v_i`), L2-normalized; logit `s_i = 10·uᵀv_i + b` (fixed scale 10, one learned scalar bias).
- **Activations:** temporal intervals → sigmoid + BCE (multi-label; stage 2 adds 2× soft IoU). Answer options → softmax + CE (single-label).
- **Training:**
  - Stage 1: head only, backbone + marker embeddings frozen, 30% of videos, head LR 3e-4, 160 updates.
  - Stage 2: language backbone + markers + head, remaining 70%, head LR 1e-4, backbone LR 5e-6 (4B) / 2e-6 (35B), 375 updates. Full fine-tune (no LoRA).
  - Vision encoder + merger frozen throughout.
  - AdamW, wd 0.01, grad clip 1.0, 5% warm-up, cosine to 10%.
- **Data:** TimeLens-100K + TimeLens2-93K (grounding); internal ~240K MCQ over 19K videos, 4 min–2 h (QA, probably not public). 2 fps. **No animal data.**
- **Compute:** 64× H200, BF16, ZeRO-2 (4B) / ZeRO-3 (35B), max seq 144K.
- **Known weaknesses:** overconfident (ECE ~8 pts), no action recognition evaluated, small-object counting failures.
- **Code/weights:** github.com/MCG-NJU/VideoJev (Apache-2.0); VideoJev-4B and -35B-A3B on Hugging Face / ModelScope.

## Key conclusions from the session
1. Swapping the head alone makes a model *structurally* Jev-like (scores out, cached/joint inference), but it's not good until trained. The head starts random; the quality gain comes from stage 2 backbone fine-tuning.
2. The trained head is tied to its backbone, so it can't be moved to another model.
3. **No animal-trained Qwen3.5 video LLM exists.** Existing animal models don't fit: MAviS (birds, Qwen2.5, images/audio), WildMatch (LLaVA, images), PriVi (V-JEPA, primates), EthoCLIP (CLIP-style, CVPR 2026). An "animal backbone" would have to be built.
4. The animal domain gap is likely in **vision**, which VideoJev never trains, so vision-encoder LoRA is the cheapest "make it animal-aware" lever.
5. **Required change for Animal Kingdom:** use the 140 class names as option candidates, but replace softmax+CE with **sigmoid+BCE** (multi-label), add a **per-class bias** (140 params) instead of one scalar, shuffle candidate order in training. Consider focal/ASL for long tail. Sample clips denser than 2 fps (AK clips are short).

## Paper claims (draft)
1. **Main:** scoring beats generating for animal behaviour (same backbone + same data, only the output type differs), and is faster.
2. **Analysis:** where to adapt (head vs language part vs vision encoder vs animal pre-training).
3. **If results hold:** unseen behaviours. Text candidates allow scoring held-out class names; a fixed head can't.

## Experiment plan
**Phase 0: novelty + positioning.** Search for any prior VideoJev/scoring-MLLM work on animals/action recognition. Collect AK SOTA and CLIP-style animal baselines. Pick venue, plan backwards from its deadline. Check whether the VideoJev repo has **training code** (not just inference).

**Phase 1: data + eval (freeze before main runs).**
- AK action recognition; val split from train; test set only for final numbers.
- Clean behaviour names once, keep fixed.
- Unseen-class split (held-out classes).
- 1–2 cross-dataset sets (e.g. MammalNet, a primate dataset).
- mAP overall + head/middle/tail.

**Phase 2: baselines.**
- Published AK best results
- CLIP-style animal models (EthoCLIP)
- Qwen3.5-4B generative zero-shot
- **Qwen3.5-4B generative fine-tuned on AK** (the key fair comparison)
- VideoJev-4B zero-shot

**Phase 3: main versions.**
| | Trained |
|---|---|
| A | head only (sigmoid/BCE, per-class bias) |
| B | A + LoRA on language part |
| C | B + LoRA on vision encoder/merger |
| D | animal fine-tune of Qwen3.5 first (extra animal data, incl. vision LoRA), then full VideoJev conversion. Run last |

**Phase 4: generalization.** Unseen behaviours (candidate scorer vs fixed 140-way head); cross-dataset zero-shot.

**Phase 5: analysis.** Ablations (per-class vs shared bias, BCE vs focal/ASL, candidate order, frames/clip); calibration; throughput vs generative baseline; confusion and per-species/tail errors.

**Phase 6: writing.** Start method/setup once Phase 1 is frozen; main table first.

**Scope:** minimum paper = Phases 1–3 (A–C) + fine-tuned generative baseline + speed. Full paper = everything incl. D, unseen behaviours, cross-dataset.

## Risks
- **Scooped:** do Phase 0 early; claims 2–3 are harder to copy.
- **Scoring doesn't beat generation:** reframe around the where-to-adapt study + speed.
- **No training code:** reimplement head + training from the paper; verify against their reported numbers.
- **Compute for D:** drop D, keep A–C, mention as future work.

## Possible link
VideoJev = System One (fast scores) vs my ACE hierarchical playbook = System Two (generative reasoning). Discussion paragraph or follow-up paper comparing/combining them on AK.

## Immediate next steps
1. Clone MCG-NJU/VideoJev; check for training code and the exact head/marker implementation.
2. Run VideoJev-4B inference on a sample to confirm the setup.
3. Get the AK action recognition data and write the class-name candidate list.
4. Implement the mAP eval (overall + head/middle/tail).
5. Zero-shot VideoJev-4B run on the AK val split.

## Sources
- VideoJev project page: https://mcg-nju.github.io/VideoJev/
- VideoJev paper: https://arxiv.org/abs/2610.18615
- Animal-Bench (NeurIPS 2024): https://github.com/PRIS-CV/Animal-Bench
- EthoCLIP (CVPR 2026): https://github.com/PRIS-CV/AnimalBand
- PriVi: https://arxiv.org/abs/2511.09675
- MAviS: https://arxiv.org/abs/2603.07294
