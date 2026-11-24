# Plan: Animal-VideoJev, an open-vocab head-only scorer for animal behaviour (settled by grilling)

## Context
Adapt VideoJev-4B (a candidate-scoring video LLM) to Animal Kingdom action recognition (140 classes, multi-label, mAP). Source: `videojev/HANDOFF.md`. Grilling (2026-11-19) narrowed the plan to fit 1x RTX 6000 Ada (48 GB, 163 GB free disk) and the user's focus: **fine-tune only the head**. Zero-shot VideoJev-4B already gives 19.8 mAP on 2,802 AK test clips (head 43.9 / mid 14.3 / tail 15.7). But its fps choice was made on test clips, so it gets redone on val.

## Settled decisions
- **Headline:** one candidate-scoring model gets strong seen-class mAP AND scores unseen behaviour names, which a fixed head can't. Scoring vs generating is a supporting result.
- **Compute:** local GPU only. Main method = head-only on frozen backbone. One LoRA row (B) shows the ceiling. C (vision LoRA) and D (animal pre-training) = future work.
- **Head:** VideoJev scorer, initialized from VideoJev-4B's trained head (random init = ablation). Sigmoid + multi-label loss, **shared scalar bias only**. Loss: BCE vs ASL picked on val; winner = main, other = ablation.
- **Candidates:** **raw AK names**, no edits.
- **Candidate order:** measure zero-shot val mAP with 2 orders. If about the same, cache 1 order; else cache ~3 shuffled orders (last layer, ~17 GB each).
- **Splits:** val = ~10% of AK train, iterative multi-label stratification (every class with >=5 clips gets >=1 val positive), fixed seed, frozen manifest. Official test only for final runs (incl. a clean zero-shot rerun).
- **Unseen classes:** ~25% (~35) held out, stratified head/mid/tail, 3 seeds. **Strict:** held-out names removed from training prompts (one cache per seed, ~51 GB); train clips lose only held-out labels. Generalized protocol only: all 140 compete; report seen mAP, unseen mAP, harmonic mean.
- **Metrics:** mAP overall + head/mid/tail (per-class AP, `get_map`); per-clip F1 at one val-tuned global threshold; top-1/top-2 F1.
- **Baselines (cheapest first):** fixed 140-way linear head on the same cached features; zero-shot generative Qwen3.5-4B scored by class-name log-likelihood (+ generated-list F1 and speed); published AK results + EthoCLIP (reported numbers); later, LoRA-tuned generative matched to B.
- **Cross-dataset:** MammalNet 12-behaviour classification, zero-shot, test split, top-1 + mAP.
- **Go/no-go:** no fixed rule; judge when A's val result is in.
- **Venue:** workshop first, project-paced. ACE / System Two link = follow-up, at most one discussion paragraph.

## Phase 1 decisions and results (2026-11-19, details in ak_eval/FINDINGS.md step 12)
- Splits frozen in `ak_eval/manifests/phase1/` (train 21,587 / val 2,417 / test 6,096; unseen seeds 0-2, 35 classes each).
- **Unseen runs drop train clips whose labels are ALL unseen** (s0 4,600 / s1 2,419 / s2 2,875 dropped) -> `unseen_seed{s}_train.jsonl`.
- fps rule chosen on val: 8 fps if clip <10 s, else 4 fps. Zero-shot val mAP 21.4 (head 42.8 / mid 19.5 / tail 17.2).
- Candidate (class-name) order matters: top-1 agrees on only 49.6% of clips across orders; primacy bias.
- **Caching (disk-light):** one cached order per training clip, a different random order per clip (~16 GB);
  val/test: 2-3 orders, averaged; unseen seeds cached one at a time and deleted after use.

## Decision 2026-11-20: closed-set framing first
After steps 15–21 (see ak_eval/FINDINGS.md): the open-vocab head loses its ability to score new names when trained
(step 18, seed 0 failed the continue rule), and the ACE playbook does not help trained heads at test time (step 21).
The user chose to go **closed-set first**: main model = hybrid head (VideoJev cosine scorer + per-class linear part)
on the frozen VideoJev-4B states (val 63.5 per-class mAP / 68.9 micro-AP). Report both metrics everywhere
(MSQNet-line numbers are micro-AP, step 19). Open-vocab (anti-forgetting fixes) is parked, not dropped.
Next for closed-set: (1) finalize the hybrid recipe on val (regularisation, epochs, seeds); (2) cache the official
test split once (3 orders); (3) generative baseline (Qwen3.5-4B, class-name log-likelihood) + speed; (4) one final
test evaluation of the frozen recipe + baselines.

## Execution order
1. Phase 0: novelty search (scoring MLLMs for animal or action recognition); collect current AK action-recognition SOTA + EthoCLIP numbers.
2. Build the stratified val manifest; redo the fps choice (8 fps <10 s / 2 fps otherwise) on val.
3. Zero-shot VideoJev-4B on val with 2 name orders → decide caching.
4. Cache frozen hidden states at `<|decide|>` + each `<|option_end|>` (last layer) for train/val.
5. Train A (head-only; BCE vs ASL) + fixed linear-head baseline on the cache.
6. Unseen split: 3 seeds, strict prompts, separate caches; train head, generalized eval.
7. Zero-shot generative log-likelihood baseline + throughput (s/clip, same GPU).
8. MammalNet zero-shot.
9. B = head + LoRA on the language model; LoRA-tuned generative baseline (choose LoRA rank/LR at this step).
10. Clean official-test runs for all final models.

After every step, update `ak_eval/FINDINGS.md` (user rule).

## Immediate actions on approval
1. Save this plan to `videojev/PLAN.md` (durable copy next to HANDOFF.md).
2. Start **Phase 1 (data + eval freeze, from HANDOFF.md)** = execution steps 2–3 plus eval prep, at medium effort:
   - Build the stratified ~10% val manifest from AK train (fixed seed) → `ak_eval/manifests/`.
   - Build the 3 unseen-class split manifests (~35 classes each, stratified head/mid/tail, strict name lists).
   - Extend the eval: `get_map` + per-clip F1 at a val-tuned global threshold + top-1/top-2 F1.
   - Redo the fps choice on val; then zero-shot VideoJev-4B on val with 2 name orders → caching decision.
   - Log every step in `ak_eval/FINDINGS.md`.
   Phase 0 (novelty/SOTA search) is still to do; it can run alongside, since it doesn't block Phase 1.

## Reuse
- `ak_eval/analyze_map.py:14` `get_map` (official per-class AP; head/mid/tail and per-family splits).
- `ak_eval/build_manifests.py`, `ak_eval/manifests/ak_official_actions.json` (140 names + head/mid/tail segments).
- `ak_eval/map_test.py`, `ak_eval/fps_test.py` (zero-shot 140-label scoring and fps logic).
- `VideoJev/timejev/staged_training.py`, `VideoJev/scripts/train.py` (stage-1 head-only training, LR/schedule defaults: head LR 3e-4, AdamW wd 0.01, clip 1.0, 5% warm-up, cosine to 10%).
- Env: `conda activate videojev` + `source VideoJev/scripts/env.sh`; model at `videojev/models/VideoJev-4B`.

## Backlog (revisit if time or headroom)
Per-class bias offset (TaskRes-style) + calibrated stacking for per-clip outputs; A+ (multi-layer readout, ~69 GB per order); LLM-written behaviour descriptions as candidates; C (vision LoRA); D (animal pre-training); second cross-dataset (primates); ACE playbook combination.

## Verification
- Sanity: the zero-shot val rerun reproduces the ~19.8-level mAP; `get_map` floors (predict-nothing / random) printed with every run.
- Cache check: head scores computed from cached states equal a live forward pass on ~20 clips (within bf16 tolerance).
- Head-only A at init (VideoJev head, before training) equals zero-shot val mAP, which confirms the wiring.
- Unseen leakage check: grep the training prompts per seed to confirm no held-out name appears.

## Final closed-set test results (2026-11-20, FINDINGS steps 24–26)
Official AK test (6,096 clips, 127 active classes), per-class mAP / micro-AP: generative Qwen3.5-4B 15.0/12.0;
VideoJev zero-shot 19.9/17.0 (3 orders 21.6/18.0); A 35.1/66.2; linear 47.8/65.5; **hybrid 51.5±0.2 / 70.9±0.3**
(hybrid − linear +3.6 sig). VideoJev 0.70 s/clip vs generative 1.28 (1.8×). Val overestimated trained heads by ~13.
Next: (1) val→test gap: explained as a dataset shift (step 27); test-like val tried and not adopted (step 28); (2) MammalNet zero-shot: done (step 29) — 695 clips (70 GB subset); VideoJev 67.9 top-1 / 69.0 mAP vs generative 70.6 / 71.1 on 666 common clips (−2.7 [−5.3, 0.0]); AK scorer advantage does not transfer; speed ~1.07× (long clips). Takeaway: lead with cheap adaptation; 'scoring beats generating' only on AK (tie on MammalNet); (3) LoRA B; (4) open-vocab fixes (optional).
