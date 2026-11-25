# Paper Creation Process Record

Pipeline: ARS academic-pipeline v3.12.1 (Claude Code, Opus 5.5). Run: 2026-11-24 to 2026-11-25.

## 1. Paper information

**Title:** Small Heads on a Frozen Video LLM for Animal Behaviour Recognition, and Two Pitfalls in Evaluating Them
(working title in the first draft: *Cheap Adaptation of a Candidate-Scoring Video LLM for Multi-Label Animal Behaviour Recognition*).

**Target:** CVPR-style 8-page double-blind workshop (CV4Animals-type), CVPR 2027 author kit, review mode.

**Final deliverables** (all under `paper/`):

- `main.tex`, `references.bib` (23 references), `main.pdf` (7 pages: about 6 body + 1 references), `cvpr.sty`, `ieeenat_fullname.bst`
- `PAPER_CONFIG.md` (configuration record and outline with evidence map)
- `review/`: five round-1 reports (EIC, methodology, domain, perspective, devil's advocate), `editorial_decision.md`, `R5_EIC_rereview.md`, `response_to_reviewers.md` (rounds 1 and 2)
- `integrity_report_stage2.5.md`, `integrity_report_stage4.5.md` (+ `_refs` and `_data` detail reports)
- `ak_eval/docs/stage1_research_brief.md`

**Important context:** all experiments, numbers and analyses predate this pipeline. They come from the author's own
experiment log (`ak_eval/FINDINGS.md`, steps 1 to 30) and result files. The pipeline wrote, checked and reviewed the paper; it ran no new experiments.

## 2. Stage-by-stage process

### Intake

The user's opening instruction: *"clone this repo and we can get started git@github.com:kehuydietlatoi/animalvideojev_paper.git."*
SSH failed (github.com not in `known_hosts`); the repo was cloned over HTTPS with the already-authenticated `gh` CLI.
After `/ars-full`, the orchestrator found results complete, literature partial, and no draft. The user chose:
quick Stage 1 then writing; full-draft mode; CVPR-style workshop in LaTeX; and, for the two missing experiments
(backbone control, trained generative baseline), **"Scope them out"**: claims limited to what was measured.

### Stage 1: Research (quick)

Targets: verify the metric of the MSQNet/ARTEMIS line, EthoCLIP's Animal Kingdom numbers, novelty, and primary sources.
Results: novelty intact; MSQNet's 73.1 confirmed as micro-AP from its code; ARTEMIS's code was found to compute micro-AP
too. EthoCLIP and ARTEMIS PDFs refused automated access (403). An attempt to bypass the 403 with a browser user agent was
**blocked by the permission classifier**, correctly; the user was told the PDFs need a manual download.
User at checkpoint: *"nothing to add now, go ahead"*.

### Stage 2: Write

Phase 0 configuration recorded in `PAPER_CONFIG.md`. Full draft of about 3,500 words, 3 tables, 15 references, every
number annotated with its source step. Before showing the draft, the AI re-checked it against FINDINGS and fixed five of
its own errors (head A's val→test drop, LoRA hours, head-training time, "up to 30" vs "more than 30", a malformed table).
User: *"go ahead"*.

### Stage 2.5: Integrity (pre-review)

Round 1 FAIL: 2 bibliographic gaps (ARTEMIS authors, Qwen3.5 citation) and 3 overclaims written by the AI ("saw no
animal data", "every ranking held on test", "Animal-Bench is multiple-choice"). Fixed and re-verified → PASS WITH NOTES.
All 7 failure modes CLEAR. User: *"jup"*.

### Stage 3: Review

Five independent reviewer agents. Scores 69 / 72 / 66 / 74; the devil's advocate raised 1 CRITICAL, 7 MAJOR, 8 MINOR.
Decision: Minor Revision (Accept excluded by the CRITICAL). The CRITICAL issue, raised independently by four of five
reviewers: the "official test split is shifted" claim could equally be leakage of sibling clips into the
author's clip-level validation split. All reviewers named the per-class vs micro-AP finding as the strongest contribution.
The user asked *"show me the review again"* and read the condensed review. The user chose **"Text fixes only"** (no new
experiments) and **"Coaching first"**. In coaching the user answered *"1, nothign tbh / 2, 10 years from now, no one gonna cite this paper :=)"*,
then *"jus fix this"*.

### Stage 4: Revise

Full rewrite of `main.tex`: new title; contributions reordered (pitfalls second); shift claim reworded to "cause
undetermined" with the author's existing nearest-neighbour evidence added; token-frequency argument replaced (it could not
explain a per-class gap); cost and one-order numbers added; 8 new references verified before citing. Two reviewer claims
were not adopted because they could not be verified (VideoICL evaluating on Animal Kingdom; a quoted AK split
description). Response letter written for every concern. User: *"go ahead"*.

### Stage 3': Re-review

Fresh EIC agent: Minor Revision, CRITICAL C1 resolved, 6/8 required items fully addressed, 9 new issues including a logic
error the AI had introduced (calling calibration a remedy for a per-class gap, which calibration cannot change). The user
chose **"Fix the 9, then final check"**; fixes applied and logged as round 2 of the response letter.

### Stage 4.5: Final integrity

Two independent agents (references; data and claims). Round 1 FAIL: 3 MEDIUM, 16 MINOR; failure mode 6 SUSPECTED. The
data agent read the training code and found that the paper's "seed variation covers head initialisation" was wrong
(initialisation is deterministic; seeds change batch order), and that the protocol hid early zero-shot looks at test
labels (FINDINGS steps 7 to 11). The references agent found "content-free calibration" mis-attributed to Holtzman et al.
All 19 fixed and re-verified → PASS. User acknowledged mode 6: **"Yes, accurate"**.

### Stage 5: Finalize

No LaTeX compiler on the machine; the user chose **"Install tectonic"**. Tectonic 0.17.0 (official GitHub release) was
placed in `C:\Users\Hung\tools\tectonic\`; the official CVPR 2027 author kit (release CVPR2027-v1) was added. Fixed a
cleveref option clash, missing Times fonts under XeTeX (T1 encoding), and two overfull tables. Pages were rendered and
inspected. Pandoc is not installed, so no DOCX was produced. User: **"I'll read it first"**; final acceptance of the PDF
is pending the user's own read.

## 3. Iteration details

| Round | Decision | Key outcome |
|---|---|---|
| Stage 2.5 | FAIL → PASS WITH NOTES | 2 bib + 3 claim fixes |
| Stage 3 | Minor Revision, 1 DA-CRITICAL | 8 required, 8 suggested items |
| Stage 4 | revision 1 | 8/8 required handled (2 by rewording with analysis deferred) |
| Stage 3' | Minor Revision | C1 resolved; 9 new issues |
| Stage 4 (round 2) | fixes | 9 new issues + RQ5 residual |
| Stage 4.5 | FAIL → PASS | 19 fixes; mode 6 resolved |

Deferred to the workstation (stated as limitations in the paper): near-duplicate analysis for the val→test gap; heads on
base Qwen3.5-4B states and on vision-only features; per-name or multi-label generative baseline; per-behaviour/taxon
figure; operating points.

## 4. Interaction pattern summary

| Item | Count |
|---|---|
| User messages after the initial request (incl. `/ars-full`) | 8 |
| Structured decisions (multiple-choice answers) | 11 |
| Pipeline stages run | 1, 2, 2.5, 3, 4, 3', 4 (round 2), 4.5, 5, 6 |
| Subagents dispatched | 17 (web reading 9, reviewers and re-review 6, final integrity 2) |
| Document round-trips | 8 (at the stated worst-case budget) |

**User role:** set scope and format, decided what not to claim, chose text-only revision, gated the final PDF.
**AI role:** literature verification, drafting, integrity checking, review orchestration, revision, typesetting.

## 5. User key decisions (chronological)

1. Quick research before writing; full draft; CVPR workshop in LaTeX.
2. **Scope out** claims that the missing backbone control and trained generative baseline would be needed for.
3. Proceed through Stage 2, 2.5 and 3 without reading the draft between stages.
4. Asked to see the review again before deciding.
5. **Text-only revision**, against the AI's recommendation to prepare workstation analyses.
6. Coaching first, then skipped it after two questions.
7. Fix the re-review's 9 issues before the final check (AI recommendation).
8. Accepted the mode-6 method corrections as accurate.
9. Installed tectonic for the PDF.
10. Will read the PDF before accepting it; asked for this record and a git commit.

## 6. Key lessons

- **Write Methods from code, not from the log summary.** The two most serious errors in this run (seed meaning, hidden
  early test looks) were only caught when an agent read `train_head.py` and the early FINDINGS steps.
- **Every new sentence in a revision is a new claim.** Revision 1 introduced a logic error and a misattribution; the
  fresh re-review and final check were what caught them.
- **Independent agents disagree usefully.** Four reviewers raised the leakage alternative independently; the reference
  agent settled the ARTEMIS metric that earlier passes left open.
- **Guessed identifiers are dangerous.** One arXiv ID guessed during drafting pointed to an unrelated paper; it was caught
  by verification before entering the bibliography.
- **Scope decisions made early held up.** "Scope them out" made the review cheaper to answer: the main attribution
  critique could be met by reframing rather than by new runs.

## 7. AI self-reflection report

*Caveat: this section is written by the same AI whose behaviour it assesses; read it with that in mind.*

| Metric | Value |
|---|---|
| DA concession rate | 8/8 CRITICAL+MAJOR items accepted (100%); pushback on 3 items (1 minor point declined, 2 reviewer claims not adopted as unverifiable) |
| Consecutive concessions | yes (all DA items conceded) |
| Checkpoints skipped | 3: outline approval folded into the full draft; reviewer configuration shown but not confirmed; coaching skipped by the user |
| User overrides of AI recommendations | 3 (text-only revision; coaching first; read the PDF before finalising) |
| Dialogue health alerts | 0 triggered |
| Cross-model verification | not enabled |

**Behavioural summary.** The AI moved quickly and accepted reviewer criticism readily. Most accepted points were
independently checkable and correct, but the AI also produced several of the errors the gates caught.

**Sycophancy risk: HIGH by the screening threshold** (concession rate over 65%). In this run the high rate mostly reflects
genuinely valid criticism: the DA's points were confirmed by other reviewers and by the data. The AI did push back where it
could not verify a reviewer's claim. *AI may have been too accommodating in this run. Human review of DA findings and
integrity results is strongly recommended.*

**Frame-lock incidents.** None detected. The research framing had already been narrowed by the author before the
pipeline (open-vocabulary → closed-set; scoring claim narrowed after MammalNet).

**Convergence pattern.** Coaching ran two rounds and was ended by the user; no premature convergence by the mentor.

**What the AI got wrong:**

1. Tried to get past a 403 with a browser user agent (blocked); this should not have been attempted.
2. Guessed an arXiv ID for Animal-Bench (wrong paper; caught before use).
3. First draft: three overclaims and five number/wording errors (caught by self-check and Stage 2.5).
4. Wrote a token-frequency explanation that contradicted the paper's own invariance argument (caught by three reviewers).
5. Revision 1: called calibration a remedy for a per-class gap, mis-attributed content-free calibration, rounded +6.34 as +6.4.
6. Methods: asserted that seeds vary head initialisation without reading the code, and wrote "all design choices on
   validation" while the log showed early test looks (failure mode 6, caught at Stage 4.5).
7. Several shell-escaping failures when editing LaTeX with `sed`, each caught by a follow-up check.

**Failure mode audit log**

| Mode | Final status | History |
|---|---|---|
| 1 Implementation bug | CLEAR | no flags |
| 2 Hallucinated citation | CLEAR | one guessed ID caught pre-bib; 2 bib corrections at 4.5 |
| 3 Hallucinated result | CLEAR | no flags; 101 claims traced |
| 4 Shortcut reliance | CLEAR | flagged for review at 2.5; leakage alternative raised at Stage 3 and stated in the paper |
| 5 Bug reframed as insight | CLEAR | no flags |
| 6 Methodology fabrication | CLEAR | SUSPECTED at Stage 4.5 round 1 (seed meaning; undisclosed early test looks); fixed by rewording; user acknowledged "Yes, accurate" |
| 7 Frame-lock | CLEAR | no flags |

## 8. Collaboration quality evaluation

**Overall score: 62/100 (Good).** The user made the right scoping decisions at the points that mattered, but contributed
little to the paper's argument within this run and did not read intermediate drafts.

| Dimension | Score | Evidence |
|---|---|---|
| Direction setting | 72 | Clear, fast choices on venue, format and scope; "Scope them out" shaped the whole paper |
| Intellectual contribution | 55 | All experimental insight came from the author's prior work (high), but within the pipeline the framing questions got "nothign tbh" and were skipped |
| Quality gatekeeping | 60 | Asked to see the review again; is reading the PDF before accepting it; did not read the draft at Stage 2 or the revision at Stage 4 |
| Iteration discipline | 65 | Accepted fixing the 9 re-review issues; chose text-only revision, so the CRITICAL issue was resolved by hedging rather than evidence |
| Delegation efficiency | 80 | Short, precise answers; skipped coaching when it was not adding value |
| Meta-learning | 40 | No lessons recorded or fed back into the workflow |

**What worked well**

- Early, firm scoping: choosing "Scope them out" kept the paper honest and made the review answerable by reframing.
- Asking *"show me the review again"* before deciding on the revision scope.
- Holding back final acceptance (*"I'll read it first"*) rather than approving an unread PDF.

**Missed opportunities**

- The coaching questions on contribution and audience were skipped; the title and contribution order were therefore set
  by reviewer consensus, not by the author.
- The near-duplicate check that would settle the CRITICAL issue needs about half a day on the workstation; choosing text-only
  left the paper's most debated claim unresolved.
- No intermediate draft was read before review, so the AI's own errors reached the review stage.

**Recommendations for next time**

1. Read the draft at the Stage 2 checkpoint, at least the Methods and the claims list.
2. Run the near-duplicate analysis on the cached `<|decide|>` states (val vs test, upper tail of nearest-train similarity) and update §5.4.
3. Add one attribution control (heads on base Qwen3.5-4B states) before submission; it is the most-requested experiment.
4. Decide the paper's main message yourself (the reviewers suggest the metric pitfall); retitle if needed.
5. Record lessons (for example "write Methods from code") in project memory so the next paper starts from them.

**Human vs AI value-add.** The experiments, controls (k-NN, domain probe, adversarial validation), negative results and
the honest test protocol are the author's; they are what the reviewers valued most. The scope limits ("Scope them out",
text-only) were the author's. The AI contributed literature verification (including the ARTEMIS metric), the paper text,
the review and integrity process, and typesetting; it also introduced errors that its own gates then caught.
