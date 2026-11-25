# Paper configuration record (ARS Stage 2, Phase 0) — confirmed 2026-11-24

| item | value |
|---|---|
| Paper type | empirical conference paper (IMRaD-style ML paper) |
| Discipline | computer vision / animal behaviour |
| Target | CVPR-style workshop (e.g. CV4Animals), ≤8 pages + references, double-blind |
| Citation format | numeric, BibTeX (`ieeenat_fullname` in the CVPR kit; `plain` until the kit is added) |
| Output | LaTeX (`paper/main.tex`, `paper/references.bib`); swap in the official CVPR workshop kit before submission |
| Language | English; no bilingual abstract |
| Claim scope | measured results only. Scoring vs generating = zero-shot only; no claim that gains come from candidate scoring rather than Qwen3.5 features (no backbone control); no SOTA claim on micro-AP (ARTEMIS metric unverified) |
| Numbers | official AK test only (val numbers only for analysis, labelled); every number traced to `ak_eval/FINDINGS.md` step or `runs/*.json` |
| Literature | only sources verified in `ak_eval/docs/stage1_research_brief.md` or this session; EthoCLIP and ARTEMIS numbers pending manual PDF check |
| Mandatory statements | data availability, ethics, AI-use disclosure in the body; CRediT, funding, COI in a camera-ready block (hidden for double-blind) |

## Outline + evidence map

1. **Introduction**: video LLMs generate text, awkward for 140-way multi-label recognition; VideoJev scores candidates. Contributions C1–C3. Evidence: steps 24–25, 30, 27.
2. **Related work**: animal behaviour datasets & recognisers (AK, MammalNet, MSQNet, AnimalMotionCLIP, ARTEMIS); video LLMs for animals (Animal-Bench); decisions read from hidden states (VideoJev, HiProbe-VAD); long-tail multi-label losses (ASL, EQL).
3. **Method**: VideoJev recap (eq. 1); AK as candidate scoring (raw logits, fps rule, name-order averaging); heads on cached states (A / linear / hybrid, eq. 2); LoRA B; generative baseline.
4. **Setup**: splits, metrics (per-class mAP vs micro-AP), test protocol, bootstrap.
5. **Results**: T1 main table (C1) — steps 24, 30; T2 scoring vs generating zero-shot, AK + MammalNet + speed (C2) — steps 25, 29; what the head needs (A vs linear vs hybrid, cosine bottleneck) — steps 16–17, 24; LoRA — step 30; evaluation pitfalls (metric, split shift T3, name order) (C3) — steps 12, 19, 27.
6. **Limitations and negative results**: backbone control, trained generative baseline, one backbone, LoRA 1 seed/1 epoch, MammalNet subset, open-vocab forgetting (step 18), playbook (step 21).
7. **Conclusion**.
