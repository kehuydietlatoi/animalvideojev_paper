# VideoJev-4B on AnimalKingdom (zero-shot, released defaults, 1x RTX 6000 Ada)

## Video grounding — AK-VG test split (3749 queries / 812 videos), threshold 0.25, 4 FPS
| Method | Training on AK | R1@0.1 | R1@0.3 | R1@0.5 | R1@0.7 | mIoU |
|---|---|---|---|---|---|---|
| LGI (AK paper, Table 4) | supervised | 50.84 | 33.51 | 19.74 | 8.94 | 22.90 |
| VSLNet (AK paper, Table 4) | supervised | 53.59 | 33.74 | 20.83 | 12.22 | 25.02 |
| **VideoJev-4B** | **none (zero-shot)** | **73.27** | **49.61** | **33.40** | **20.89** | **37.02** |

Threshold check on a 519-query train-split subset: 0.25 is ~optimal (mIoU 34.2; other thresholds within ~0.5), so no tuning applied.
Weakness: short segments. GT < 5% of video: mIoU 20.4; GT > 40%: mIoU 66.3. Predictions average 14.5 s vs 6.2 s GT (over-long).

## Action MCQ — AK action-recognition val, 500 random clips, 5-way (1 GT action + 4 non-GT distractors)
Accuracy 71.6% (chance 20%). Hardest: Shaking Head 50%, Attending 55%, Flying 57%, Sensing 61%. Easiest: Moving 94%, Swimming 93%, Eating 92%.
Note: this is a custom MCQ protocol, not comparable to the AK mAP benchmark.

Files: manifests/ (inputs), runs/*/custom/predictions.jsonl, build_manifests.py, analyze.py, sweep.py
