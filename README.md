# orbit-forgetting-uplink

**Status: finished, 12 Dec 2026; follow-up added 15 Dec 2026 (phases 4 to 6).** Nine experiments, about 4 h 10 of free Kaggle GPU. Full write-up: [`docs/REPORT.md`](docs/REPORT.md) (French: [`docs/RAPPORT_FR.md`](docs/RAPPORT_FR.md)).

## What this is

A satellite that learns a new task in orbit forgets the old one. To revise, the ground would have to send old examples back up. But a nanosatellite uplink is tiny: about 100 KB per day for a mission like SpIRIT.

This project measures one thing: **how many uplink bytes it takes to repair that forgetting**, and whether a trick can cut that number.

We use EuroSAT (Sentinel-2 image patches, 10 land-cover classes). A ResNet-18 learns 5 classes, then the other 5. It keeps 5 images per old class on board. Everything is scored as a "share of the ceiling": what a method recovers on the old classes, divided by what the model's body still allows.

## What we found

| Finding | Number | Evidence |
| --- | --- | --- |
| Most of the forgetting is in the last layer: the body still separates the old classes | a new last layer on the frozen body reaches 82 to 87 % on old classes; the old one picks them 0 % of the time | phases 0, 0b |
| With nothing from the ground, the satellite repairs a bit more than half | 57 % of the ceiling (balanced last-layer retraining, 5 images per class) | phase 0b-bis, `results/p12_phase1.json` |
| Self-labelling its own images helps at zero bytes, **if it picks at random within each class** | +7.0 points [+4.3; +9.1] over the bank alone, 10 new seeds. Keeping "the most confident" gets worse as the pool grows (down to −4.4) | `results/p12_phase3b.json` |
| Ground images are the real lever | 45 to 135 images per class for ~90 % of the ceiling: 0.4 to 1.3 MB, 4 to 13 days of uplink | `results/p12_phase1.json` |
| One mean per class instead of images | caps at ~60 % | `results/p12_phase1.json` |
| Choosing images (coreset, BADGE) with the pre-launch model | 6 to 18 points worse than random | `results/p12_phase2.json` |
| Choosing images with an up-to-date view (a rank-8 drift map sent down, 28 KB) | no rule beats random, even with a perfect view: errors, typical errors, minus-the-easy all land within ~±2 points at 45 images per class. Random is diverse, and diversity is what repairs | `results/p12_phase4.json` to `p12_phase6.json` (report section 12) |
| Strong JPEG compression | quality 25 loses 5.3 points for bytes ÷ 2.07; quality 50 loses 2.3 points for about −42 % bytes | `results/p12_phase3.json` |

Short version: **the satellite can do the first half alone, a bit more with random self-labelling. For the rest, no trick we tested replaces days of uplink, not even choosing images with an up-to-date view.** Mostly a well-measured negative result.

Limits: one dataset split at random (not by place), one model, one 2-task sequence, the same test set for every phase (never used for tuning). See section 10 of the report.

## How to reproduce

Everything ran on Kaggle (free GPU T4). Each script downloads EuroSAT itself and checks the judge fingerprint.

1. Open a notebook from `notebooks/` on Kaggle (File → Import Notebook). For phases 0 and 0b, paste the script from `src/` into one cell.
2. Settings: Accelerator **GPU T4**, Internet **on**.
3. Run all. The results JSON is written to `/kaggle/working/`.

Local test on fake images (no GPU, no download): `python src/phase3b.py --faux`.

| Script | What it does | GPU time (approx.) |
| --- | --- | --- |
| `phase0_short_trial`, `phase0` | is forgetting repairable at zero bytes? | ≈ 3 + 26 min |
| `phase0b`, `phase0b_bis` | last-layer fixes at zero bytes | ≈ 15 + 14 min |
| `phase1` | bytes needed: random images vs class means | ≈ 25 min |
| `phase2` | chosen images vs random | ≈ 26 min |
| `phase3` | self-labelling and JPEG compression | ≈ 38 min |
| `phase3b` | replication: random vs most-confident self-labelling | ≈ 19 min |
| `phase4` | choosing with an up-to-date view (drift map) | ≈ 17 min |
| `phase5` | misclassified but typical images | ≈ 27 min |
| `phase6` | random minus the easiest images, 20 new seeds | ≈ 38 min |

Code comments and variable names are in French.

## Data and licence

- **Code**: MIT (see `LICENSE`).
- **EuroSAT**: Helber et al., *IEEE JSTARS* 2019. Listed under the MIT licence by its authors (github.com/phelber/EuroSAT); built from Copernicus Sentinel-2 data. The scripts download it; no images are stored here.
- **SpIRIT uplink rates**: Joukhadar et al., CVPR 2026 (AI4Space workshop). Used as an order of magnitude only.

## Author

Axel Philippe, Caen, France. Built with Claude (Anthropic) as a learning project on AI for space. Each experiment plan was reviewed by GPT (OpenAI) before running.
