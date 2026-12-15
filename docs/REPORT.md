# How many uplink bytes does it take to repair forgetting in orbit?

Final report, 12 December 2026. Six experiments on Kaggle (free T4 GPU), 10 to 12 December 2026. French version: [RAPPORT_FR.md](RAPPORT_FR.md). Raw numbers: `results/`.
**Updated 15 Dec 2026**: phases 4 to 6 (choosing with an up-to-date view) added as section 12.

## The short version
- **The problem.** A satellite learns a new task in orbit and forgets the old one. To revise, the ground would have to send old examples back up. But the uplink is tiny: about 100 KB per day on a nanosatellite like SpIRIT.
- **The question.** How many bytes must the ground send to repair the forgetting? Can a trick reduce that number?
- **What we found.**
  1. **Most of the forgetting is "fake".** The model can still tell the old classes apart. Its last layer, the one that votes, simply stops choosing them.
  2. **With nothing from the ground, the satellite repairs a bit more than half.** It keeps 5 images per old class on board and retrains its last layer on balanced batches: about 57 % of what can be repaired.
  3. **It can gain another 6 to 7 points alone, at zero bytes.** It labels its own new images with its own model and keeps 100 per class, **picked at random**. Keeping the most confident ones fails: they are easy, similar images that teach nothing.
  4. **Beyond that, the ground must send images**: 45 to 135 per class for about 90 % of what can be repaired. That is 0.4 to 1.3 MB, or **4 to 13 days** of uplink.
  5. **No trick we tested cuts that number much**: not summaries, not choosing the images, not strong compression.

## 1. Question and gap
**Goal.** Find out whether a model can spot what it forgot and repair it with a few targeted examples, so a satellite only receives what it forgot.

**Gap (judged half open on 10 Dec).** Nobody had measured, in uplink bytes, whether a model that keeps a small bank of examples on board can (a) detect what it forgot, (b) ask nothing for "fake" forgetting, and (c) ask only for the examples it needs for real forgetting. Each piece already exists: fake forgetting (Zheng et al., ICLR 2025), replay of what is being forgotten (Thede et al., arXiv 2609.40089), a few labels sent up to a nanosatellite (SpIRIT / TFIT, Joukhadar et al., CVPR 2026 AI4Space workshop). Our aim was the full loop, measured in bytes, not a new method.

## 2. Setup (same in every phase)
| Item | Choice |
| --- | --- |
| Images | EuroSAT RGB: Sentinel-2 patches, 64 × 64 px, 10 land-cover classes |
| Tasks | Task 1 = 5 classes, then task 2 = the other 5 |
| Model | ResNet-18 pretrained on ImageNet, 5 epochs per task |
| On board | A bank of 5 images per old class, kept from task 1 |
| Repeats | 5 seeds (10 new seeds in phase 3b), plus 2 other class draws for robustness |
| Judge | Frozen scoring code, fingerprint `b7a44157d180527d`, checked on every run |
| Metric | "Share of ceiling": accuracy recovered on old classes, divided by what the frozen body still allows (ceiling D: a new last layer trained on all data, ~87 %) |
| Rules | Each plan reviewed by a second model (GPT) before running; decision rule written before each run; test set never used for tuning |

## 3. The six experiments
| Phase (date) | Question | Measured answer | Verdict |
| --- | --- | --- | --- |
| **0** (10 Dec) | Can forgetting be repaired at zero bytes? | Partly: 15 to 44 %. The body still allows ~82 %: the forgetting sits in the last layer. | Gap open |
| **0b / 0b-bis** (10 Dec) | A better last-layer fix, still at zero bytes? | Balanced batches (E1): 57 % of the ceiling. Data-free fixes (WA, BiC, constant shift) all fail. | Gap open |
| **1** (11 Dec) | How many bytes from the ground for 90 % of the ceiling? | 45 to 135 images per class (0.4 to 1.3 MB). One mean per class caps at 60 %. | H1 lost, H2 holds |
| **2** (11 Dec) | Do chosen images beat random ones? | No: −6 to −18 points for coreset and BADGE. Splitting the budget across classes: ~0. | H3 lost |
| **3** (12 Dec) | On-board self-labelling, and strong compression? | Self-labelling ("most confident", pool of 5,000): −1.5. JPEG quality 25: −5.3 points for bytes ÷ 2. | H4 and H5 lost |
| **3b** (12 Dec) | Does the +6.9 seen with a pool of 1,000 hold? Where does it come from? | Yes: +6.0 on 10 new seeds. It comes from the picking rule: random within the class, +7.0; "most confident" gets worse as the pool grows. | H4b and H6: useful gain |

## 4. The curve that sums it up
Share of the ceiling, by what the satellite has. Random images, E1 repair, held-out test set. Phase 1 (5 seeds), except the line marked 3b (10 new seeds).

| What the satellite has | Share of ceiling | Uplink bytes | Days of SpIRIT uplink (~100 KB/day) |
| --- | --- | --- | --- |
| Bank only (5 images per class) | 56 to 57 % | 0 | 0 |
| Bank + random self-labelling (3b) | **~63 %** | **0** | **0** |
| + 5 ground images per class | 70 % | 49 KB | 0.5 |
| + 15 images | 79 % | 147 KB | 1.5 |
| + 45 images | 88 % | 442 KB | 4.4 |
| + 135 images | 96 % | 1.3 MB | 13 |
| + 405 images | 96 % | 4.0 MB | 40 |

Each time the number of images triples, the share gains about 10 points, up to 135. After that, nothing. Self-labelling is worth roughly 3 extra ground images per class (estimate from phase 3, treat with care).

## 5. What holds (rules written before, held-out test set)
1. **The forgetting sits mostly in the last layer.** After task 2 it never picks an old class; the body still allows ~87 %. Same finding as Davari et al. (2022) and Zheng et al. (ICLR 2025), here on satellite images.
2. **The best zero-byte fix recovers ~57 % of the ceiling** (E1: balanced batches, bank of 5 per class).
3. **Data-free fixes fail** (WA, BiC, constant shift).
4. **One mean per class is not enough**: ~60 %, whether it comes from 1 or 405 images.
5. **45 to 135 images per class are needed for 90 % of the ceiling.** Confirmed on 2 other class draws.
6. **Choosing images with the pre-launch model does worse than random** (−6 to −18 points). These methods pick unusual images, which confuse a body that has changed.
7. **Splitting the budget across classes brings almost nothing**: even an oracle gains at most 1.7 points.
8. **Strong compression costs points**: JPEG quality 25 loses 5.3 points at 45 images, for bytes ÷ 2.07. Shrinking images to 32 × 32 is a disaster (−12 to −53 points).
9. **Self-labelling helps at zero bytes, on one condition: pick at random among the images the model puts in each class.** +7.0 [+4.3; +9.1] over the bank alone (10 new seeds). Keeping "the most confident" gets worse as the pool grows (from +6.0 down to −4.4). Random picks have fewer correct labels (65 % vs 77 %) and still win: **variety matters more than label accuracy.**

## 6. What failed, and why
| Failure | Why | Lesson |
| --- | --- | --- |
| H1: a summary (one mean per class) is as good as images | One point per class draws borders that are too simple | Summaries need more than one point |
| H3: choosing images pays | The ground chooses with an outdated model; unusual images confuse | Choosing only makes sense with an up-to-date view of the model |
| H4: "most confident" self-labelling beats the bank | The most confident images are easy and alike; a bigger pool makes it worse | Fixed in 3b: pick at random for variety |
| H5: JPEG quality 25 costs almost nothing | The body learned on clean images; artefacts hurt | Quality 50 is a possible trade-off: about −42 % bytes for −2.3 points |
| E1-1000 control in phase 3b | With 5 images per class, 1,000 steps overfit | It inflated H4b (+11.1); the real gain against the best control is +6.0 |
| On-board detection of forgetting (part (a) of the gap) | Rank correlation 0.44 on average, from −0.03 to 0.90 by seed | A hint, not a reliable measure |

## 7. Answer to the gap
| Part of the gap | Answer on this setup |
| --- | --- |
| (a) Detect what it forgot | **Half**: a hint (correlation 0.44), not a reliable measure. And spending by forgetting level brings almost nothing. |
| (b) Ask nothing for fake forgetting | **Yes**: ~57 % of the ceiling with the bank, ~63 % with random self-labelling. Zero bytes. |
| (c) Ask only for what is needed | **No**: choosing does not beat random. The lever is the number of images (45 to 135 per class). Only mild compression (quality 50) saves a little. |

**Verdict: on this setup, repairing forgetting costs mostly in number of images sent. The satellite can do the first half alone, a bit more with random self-labelling. For the rest, no trick we tested replaces days of uplink.** Mostly a well-measured negative result, with one small positive one.

## 8. Open anomalies
- **Replaying the bank during task 2 hurts the repair**: 23 % of the ceiling after training with replay, against 57 % without. Seen in phases 0, 0b and 1. Not explained.
- **Seed 7 in phase 3b**: no method helps (−2 to −4 points). Not explained.

## 9. Cost
- Kaggle T4 GPU: about **2 h 50** for the six experiments.
- Three days of work (10 to 12 December 2026).
- Every plan was reviewed by GPT before running. It found two real flaws: a budget grid that made H2 impossible to lose (phase 1), and a 1,000-step vs 200-step comparison (phase 3b). The fix for the second gave a control that turned out too weak; the correction is noted above.

## 10. Limits
- One dataset (EuroSAT), split at random and not by place: nearby images may sit in both training and test.
- One model (ResNet-18), one sequence of 2 tasks.
- The same test set served all phases. Nothing was tuned on it, but it was looked at often.
- The ceiling D varies a lot by seed (75 to 103 %): shares are noisy by about ±3 to 4 points.
- SpIRIT rates (100 KB/day up, 1 MB/day down) are an order of magnitude, not a real mission.
- The phase 3b result (point 9) comes from a recipe spotted in phase 3. It was replicated on 10 new seeds, not on a new test set.

## 11. Still open
1. **Confirm random self-labelling elsewhere**: a fresh test set, a split by place, or another image dataset.
2. **A better summary than the mean**: several means per class, or synthetic images.
3. **Choose with an up-to-date view**: the satellite describes its images to the ground in a few bytes, and the ground picks from that. **Tested on 14–15 Dec (phases 4 to 6): does not beat random. See section 12.**
4. **The replay anomaly**: why replay during task 2 hurts the repair.
5. **FeTrIL without sending the whole body down**: 73 % of the ceiling for 5 KB up, but it first needs 22 MB down.

## 12. Follow-up (14–15 Dec 2026): choosing images with an up-to-date view — phases 4 to 6
Open item 3 ("choose with an up-to-date view") was tested in three more experiments, under the same rules (plan reviewed by GPT, decision rule written before, new seeds). The idea: in phase 2 the ground chose with the pre-launch model, an out-of-date view. What if it had a current one? The satellite learns on board a **drift map** (how its features moved) and sends it down. Cut to **rank 8**, it weighs 17 KB (28 KB with the last layer).

| Phase (date) | Question | Measured answer | Verdict |
| --- | --- | --- | --- |
| **4** (14 Dec) | Does an up-to-date view rescue image selection? | Not for coverage: even with a perfect view, −4 to −10 points. Targeting misclassified images with the map: +2.6 [+1.3; +3.9] at 15 images per class, but 0 at 45 and on two other class draws. | H7 undetermined; H8 positive but < 3 points |
| **5** (14 Dec) | Keep misclassified but "typical" images (close to their class centre)? | −2.2 [−4.1; −0.1]. Picking "typical" kills diversity, and diversity matters most (+3.7 points per SD). Phase 4's +2.6 does not replicate. | H9 lost |
| **6** (15 Dec) | Random picks after removing the easiest images (phase 5's best exploratory signal)? | −0.2 [−2.0; +1.6] on 20 new seeds. Even with the true view: only +0.5 to +0.9. | H10 lost |

**What these three phases add:**
1. **No selection rule beats random on this setup**, even with a perfect view of the current model: coverage, errors, typical errors, typical, minus-the-easy. The best one, with the perfect view, gains ~1 to 4 points at 15 images per class, and nothing at 45.
2. **The measured reason:** random is diverse by construction. Any rule that narrows the pick (atypical, typical) loses diversity, and last-layer repair mostly benefits from diversity. Harder images (more errors, higher loss) barely help.
3. **The drift map is cheap but blurry.** At rank 8 it keeps most of the full map (30× fewer bytes), but it finds the easy images barely better than chance.
4. **Two exploratory effects in a row vanished** when re-run on new seeds (phase 4 → 5, then 5 → 6). With ~20 conditions on 10 seeds, one or two intervals above 0 by chance are expected. That is why every data-driven idea was re-run before being believed.
5. **Random saturates fast** (phase 6, 20 seeds): 78 % of the ceiling at 15 images per class, 84 % at 30, then ~87 % from 90 to 135.

**Updated answer to gap (c):** no, and now even with an up-to-date view. To save bytes, the lever is not *which* images to send but *how many* (the low end of the curve, 5 to 30 per class) or *how to repair* (more than the last layer). The image-selection line is closed.

Cost of the follow-up: ~1 h 20 of T4 GPU (17, 27 and 38 min), ~4 h 10 for the whole project. Data: `results/p12_phase4.json`, `p12_phase5.json`, `p12_phase6.json`.

## Sources
- Measurements: `results/p12_phase1.json` to `p12_phase3b.json` (Kaggle, 11 and 12 Dec 2026). Phases 0 and 0b raw outputs were not archived; their numbers come from the run logs.
- Zheng et al., ICLR 2025 (arXiv 2501.13453). Davari et al., 2022. Thede et al., arXiv 2609.40089. Joukhadar et al., SpIRIT / TFIT, CVPR 2026 (AI4Space workshop).
- EuroSAT: Helber et al., *IEEE JSTARS* 2019.
