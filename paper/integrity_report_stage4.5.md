# Final Integrity Verification — Stage 4.5 (final-check), 2026-11-24

Fresh verification by two independent agents; detailed reports:
`integrity_report_stage4.5_refs.md` (Phases A, B, D) and `integrity_report_stage4.5_data.md` (Phases C, E, failure modes).

## Verdict
Round 1: **FAIL** (0 SERIOUS, 3 MEDIUM, 16 MINOR; failure mode 6 SUSPECTED) → all 19 items corrected → corrected items
re-verified → **PASS**.

## Round-1 findings and corrections
| ID | Issue | Correction (main.tex / references.bib) | Re-verified |
|---|---|---|---|
| data IL-MEDIUM-1 | "Seed variation covers head initialisation" — init is deterministic; seeds vary batch order | §4: "Head initialisation is deterministic, so seeds vary only the mini-batch order" | train_head.py per data report ✓ |
| data IL-MEDIUM-2 | Protocol omitted early zero-shot test looks (FINDINGS steps 7–11); fps rule first found on test | §4 Protocol discloses the early test looks and the re-choice on val; §3.2 "a rule we confirmed on our validation split" | FINDINGS steps 7–12 ✓ |
| refs IL-MEDIUM-1 | "Content-free calibration" attributed to Holtzman et al. (that is Zhao et al.) | §3.5 → "Domain-conditional PMI~\cite{holtzman2021surface}" | Holtzman et al. propose domain-conditional PMI ✓ |
| data MINOR-1 | 49.6% is canonical vs one random order | §3.2 wording | ✓ |
| data MINOR-2 | Probe AUC ≈0.63 (mean 0.634) | §5.4 | gap_diag.json ✓ |
| data MINOR-3 | Order-averaging gain 5.6 (seed 0) | §5.1 | 64.18 − 58.58 ✓ |
| data MINOR-4 | A drop 4.9 | Table 3, §5.4 | 40.08 − 35.14 ✓ |
| data MINOR-5 | 1-order hybrid is seed 0 | §5.1 | tv_eval.json ✓ |
| data MINOR-6 | Subset median clip 36 s | §5.3 | data report ✓ |
| data MINOR-7 | Speed clip counts | Table 2 caption (195 AK / 60 MammalNet) | speed_vj.json n=195, mn_speed.json n=60 ✓ |
| data MINOR-8 | Bootstrap resamples 300/200 | §4 Protocol | final_test.json, test_compare.json ✓ |
| data MINOR-9 | MammalNet mean class acc promised, not reported | Table 2 row 63.3 / 60.1, −3.2 [−8.5, +1.0] | mn_eval.json ✓ |
| data MINOR-10 | Softmax pilot used 139-name list | §3.2 | FINDINGS step 5–6 ✓ |
| data MINOR-11 | 160-epoch run not mentioned | §3.3 parenthetical | FINDINGS step 22 ✓ |
| data MINOR-12 | LoRA drop "matches" → "is similar to" | §5.4 | ✓ |
| data MINOR-13 | Names end in "." | §3.2 "unedited apart from a trailing period" | ✓ |
| refs MINOR-1 | ASL ICCV author order | bib `ridnik2021asl` (Ridnik first, pp. 82–91, DOI) | CVF open access (Ridnik_..._ICCV_2021_paper) ✓ |
| refs MINOR-2 | VideoICL published at CVPR 2025 | bib `kim2025videoicl` (pp. 3295–3305, DOI) | researchr / mlanthology / CVPR 2025 poster ✓ |
| refs MINOR-3 | "Qwen3.5 backbones" | §2 "Qwen backbones (Qwen3.5-4B and a larger Qwen3.6 model)" | VideoJev paper ✓ |

Also resolved: the data agent's note that "ARTEMIS released code computes micro-AP" lacked support in FINDINGS — the
references agent verified it in `artemis_code/main.py` and in the ensemble code behind the 79.82.

## Final state
- References: 23/23 exist; bibliographic data verified; 0 orphan / 0 dangling (script check after corrections).
- Citation context: 45/45 instances support their sentences after the Holtzman fix.
- Claims: 101 claim rows traced to FINDINGS / runs JSON; 0 MAJOR_DISTORTION, 0 UNVERIFIABLE; the 9 MINOR_DISTORTION rows corrected above.
- Originality (D1): 20/36 paragraphs (56%) spot-checked: 19 ORIGINAL, 1 cited PARAPHRASE, 0 CLOSE_MATCH/VERBATIM.

## Failure-mode checklist (final)
| Mode | Stage 2.5 | Stage 4.5 round 1 | Final |
|---|---|---|---|
| 1 Implementation bug | CLEAR | CLEAR | CLEAR |
| 2 Hallucinated citation | CLEAR | CLEAR (refs agent: 23/23 exist; 2 minor bib fixes) | CLEAR |
| 3 Hallucinated result | CLEAR | CLEAR | CLEAR |
| 4 Shortcut reliance | CLEAR (flag) | CLEAR | CLEAR |
| 5 Bug reframed as insight | CLEAR | CLEAR | CLEAR |
| 6 Methodology fabrication | CLEAR | **SUSPECTED** (seed meaning; undisclosed early test looks) | CLEAR after revision — awaiting user acknowledgement |
| 7 Frame-lock | CLEAR | CLEAR | CLEAR |

## Tool limitation disclaimer
Originality check is a heuristic web spot check, not plagiarism software. DBLP and OpenReview blocked automated
access; affected items were verified through other primary sources.
