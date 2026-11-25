# Academic Integrity Verification Report — Stage 2.5 (pre-review), 2026-11-24

## Verdict
Round 1: **FAIL** (2 MEDIUM bibliographic, 3 MEDIUM claim issues) → corrected → re-verified → **PASS WITH NOTES**.

## Summary
| Category | Total | Passed | Issues |
|---|---|---|---|
| Reference existence (A1) | 15 | 15 | 0 |
| Bibliographic accuracy (A2) | 15 | 15 after fix | 2 fixed (ARTEMIS authors/volume; Qwen3.5 citation) |
| Ghost citations (A3) | 15 cited / 15 listed | — | 0 orphan / 0 dangling |
| Citation context (B1) | 15/15 (100%) | 13 + 2 fixed | Animal-Bench "multiple-choice" claim removed; ARTEMIS metric wording updated |
| Statistical data (C1/C2) | all table + text numbers | all match | 0 (checked against `ak_eval/runs/*.json`) |
| Originality (D1) | 2 distinctive passages searched (spot check) | 2 ORIGINAL | 0 |
| Claims (E) | 14 sampled (≥30%) | 11 + 3 fixed | 3 MEDIUM fixed |

## Issue list
### MEDIUM (fixed)
| ID | Location | Issue | Correction / source |
|---|---|---|---|
| IL-MEDIUM-1 | bib `artemis2025` | authors, volume, pages missing | Fazzari, Romano, Falchi, Stefanini; IJMLC 16(9):5877–5892 — authors' BibTeX, github.com/edofazza/ARTEMIS |
| IL-MEDIUM-2 | bib `qwen35` | cited as model card | official citation from the HF model card: "Qwen3.5: Towards Native Multimodal Agents", Qwen Team, Feb 2026 |
| IL-MEDIUM-3 | §1 | "saw no animal data" — VideoJev's internal QA data are not public | → "its listed training data include no animal-behaviour dataset" |
| IL-MEDIUM-4 | §5.5 | "every ranking we made on validation held on test" — FINDINGS step 24 confirms only the main comparison | → final ranking hybrid > linear > A > zero-shot held on both splits |
| IL-MEDIUM-5 | §2 | Animal-Bench "multiple-choice format" not in any source read | removed |

### MINOR (fixed / notes)
| ID | Location | Note |
|---|---|---|
| IL-MINOR-1 | Table 1 caption, §5.5 | ARTEMIS metric now verified in its code (`artemis_code/main.py`: `MultilabelAveragePrecision(..., average='micro')`); wording updated. Its ensemble script's metric (`ensemble/ensemble.py`) not read. |
| IL-MINOR-2 | §3.2 | softmax pilot was on 400 *training* clips; stated |
| IL-MINOR-3 | §6 | EthoCLIP sentence reworded (no numbers cited) |

### Notes (UNVERIFIABLE_ACCESS, non-blocking)
- AK paper Table 2 (I3D/SlowFast/X3D × CE/EQL rows): read via two independent model-extracted copies (arXiv HTML v2, ar5iv), identical to each other and to FINDINGS step 11; not seen verbatim (arXiv PDF > 10 MB fetch limit, CVF 403). **Author: confirm against the PDF.**
- EthoCLIP and ARTEMIS full texts: 403 / login. Not cited for numbers beyond ARTEMIS's abstract-level 79.82.
- Related work gap for Stage 3: a frozen video foundation model evaluated on animal behaviour (bioRxiv 10.1101/2024.07.30.605655) and PriVi (arXiv 2511.09675) are relevant and not cited.

## Data audit (C1/C2, Modes 1/3/6)
| paper number | source | value in file |
|---|---|---|
| hybrid 51.5 ± 0.2 / 70.9 ± 0.3, 69.5/58.3/45.3 | final_test.json rows s0–s2 | 51.53 (sd 0.25) / 70.88 (sd 0.33); 69.48/58.27/45.34 |
| linear 47.8 / 65.5; A 35.1 / 66.2; zero-shot 21.6 / 18.0 | final_test.json | 47.83/65.46; 35.14/66.19; 21.61/17.99 |
| hybrid − linear +3.6 [2.1, 5.0] | final_test.json bootstrap | 3.58 [2.10, 4.96] |
| generative 15.0 (38.7/10.2/11.7) / 12.0; VJ o0 19.9 / 17.0 | final_test.json → generative | 14.98 / 12.01; 19.86 / 17.00 |
| Δ +4.9 [3.4, 6.2]; micro +5.0 [4.6, 5.4] | generative.bootstrap | point 4.88, boot mean 4.84 [3.42, 6.25]; 4.99 [4.59, 5.37] |
| 0.70 vs 1.28 s/clip, 1.8× | speed_vj.json | 0.699 / 1.276, 1.83 |
| LoRA 57.9 (76.0/65.4/51.4) / 77.7; +6.5 [4.8, 8.3]; tail +6.4 [3.5, 9.2]; micro +6.8 [6.5, 7.1] | lora/B_r16/test_compare.json | 57.87 (76.02/65.36/51.38) / 77.65; 6.52 [4.75, 8.33]; 6.35 [3.52, 9.20]; 6.82 [6.47, 7.14] |
| k-NN 54.0 → 40.9; AUC 0.49–0.51 / 0.62–0.65 | gap_diag.json | 53.97 → 40.88; [0.493, 0.495, 0.509] / [0.621, 0.647, 0.636] |
| MammalNet 67.9/69.0 vs 70.6/71.1; −2.7 [−5.3, 0.0]; −2.1 [−6.0, 1.7] | mn_eval.json | match |
| 6.56 vs 7.03 s, 1.07× | mn_speed.json | 6.560 / 7.031, 1.072 |
| val numbers (64.3, 61.0, 40.1, 21.1, 69.5; steps 15–17, 22, 30) | FINDINGS + step logs | match logs (not re-derived from checkpoints; .pt files are on the workstation) |
| Methods hyper-parameters | FINDINGS steps 13–15, 22, 23, 30 | match |

## AI research failure-mode checklist (7 modes)
| Mode | Status | Evidence |
|---|---|---|
| 1 Implementation bug | CLEAR | cache vs live logits |Δ| = 0 (200 clips/split); LoRA step-0 equivalence |Δ| = 0; val sanity recomputation exact; random-score floors printed; seed std varies (0.25 / 0.33), not constant |
| 2 Hallucinated citation | CLEAR (after fixes) | 15/15 verified with audit trail; one ID guessed during drafting (Animal-Bench 2410.09733) was caught and never entered the bib |
| 3 Hallucinated result | CLEAR | every test number traced to a saved JSON (table above); seeds = 3 run dirs `c_ep80{,_s1,_s2}` |
| 4 Shortcut reliance | CLEAR, flag for Stage 3 | paper claims no mechanism (backbone control missing, stated in §6); hybrid > linear tested against a strong same-feature baseline. Reviewer should probe scene/source-video memorisation (val→test shift) |
| 5 Bug reframed as insight | CLEAR | the "surprising" split shift is reproduced by an independent method (k-NN, no training) and a domain probe, and is absent for zero-shot; name-order effect replicated on two runs |
| 6 Methodology fabrication | CLEAR (after IL-MEDIUM-4) | all Methods numbers match logs; one overgeneralised sentence fixed |
| 7 Frame-lock | CLEAR | framing was revised during research on evidence (open-vocab → closed-set, 2026-11-20; scoring claim narrowed after MammalNet) |

No mode SUSPECTED; no block.

## Audit trail (Phase A)
| ref | query / page | result |
|---|---|---|
| zhu2026videojev | arxiv.org/abs/2610.18615 + html | title, 18 authors, 13 Oct 2026 |
| ng2022animal | arxiv.org/abs/2204.08129 | authors, "Accepted by CVPR2022 (Oral)" |
| chen2023mammalnet | arxiv.org/abs/2306.00576 | authors, "CVPR 2023 proceeding" |
| mondal2023msqnet | arxiv.org/abs/2307.10763 | authors, ICCVW 2023, DOI 10.1109/ICCVW60793.2023.00086 |
| zhong2024animalmotionclip | arxiv.org/abs/2505.00569 | authors, CV4Animals @ CVPR 2024 |
| artemis2025 | search "ARTEMIS: animal recognition through enhanced multimodal integration system" authors → github.com/edofazza/ARTEMIS | authors' BibTeX; DOI 10.1007/s13042-025-02602-3 |
| jing2024animalbench | search title + NeurIPS 2024 → neurips.cc/virtual/2024/poster/96080 | 7 authors |
| cai2025hiprobe | arxiv.org/abs/2507.17394 | 4 authors, "Accepted by ACM MM 2025" |
| hu2022lora | arxiv.org/abs/2106.09685; iclr.cc/virtual/2022/poster/6319 | 8 authors, ICLR 2022 |
| benbaruch2021asl | arxiv.org/abs/2009.14119 | 7 authors, ICCV 2021 |
| carreira2017i3d | arxiv.org/abs/1705.07750; search (CVPR 2017 pp. 6299–6308) | match |
| feichtenhofer2019slowfast | arxiv.org/abs/1812.03982; search (ICCV 2019 pp. 6202–6211) | match |
| feichtenhofer2020x3d | arxiv.org/abs/2004.04730 | "CVPR 2020 (Oral)" |
| tan2020eql | arxiv.org/abs/2003.05176 | 7 authors, CVPR 2020 |
| qwen35 | huggingface.co/Qwen/Qwen3.5-4B | model card citation block |

## Tool limitation disclaimer
Originality (Phase D) was a heuristic web spot check, not plagiarism software; run iThenticate/Turnitin before
submission if the venue requires it. Semantic Scholar batch check (A0) was not run; all references went through A1.
