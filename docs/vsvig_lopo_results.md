# Detector B (VSViG-base) retrained leave-one-patient-out: results

Preregistration: `docs/vsvig_lopo_preregistration.md`, written before any training or scoring on held-out
patients. Code: `src/detector_b/train_lopo.py` (training), `src/detector_b/score.py` (scoring, same functions as
Detector A in `src/detector_a/scoring.py`). Research use only; not a medical device, not for clinical decisions.

Data: WU-SAHZU EMU video set (14 patients; the same labelled videos, 33 labelled seizures and 3.73 h of
interictal video as `docs/detector_a_results.md`). Keypoints come from the same `src/batch_extract.py`
extraction (RTMPose via rtmlib, 6 samples/s). Per-second probabilities and the model files stay out of the
repository with the data.

What was run, as preregistered: the VSViG-base architecture with random initialisation (the released weights are
not used), trained on 13 patients and scored on the 14th, 14 times. BCE loss with a positive-class weight,
AdamW (learning rate 3e-4, weight decay 1e-2), batch 32, 10 epochs, fp16 autocast, seed 0, last-epoch weights, no
augmentation, no tuning on held-out patients. A window is the last 5 s (30 samples) ending at each whole second.
Detector A's post-processing and scoring apply unchanged: 5 s trailing mean, a run of at least 3 s at or above
the threshold is a flagged segment, runs under 30 s apart are merged, and a flag counts as a detection if it
overlaps [clinical onset - 30 s, min(clinical onset + 120 s, recording end) + 60 s].

Hardware: training ran on one Windows PC with an NVIDIA GeForce RTX 5060 Ti (PyTorch, fp16 autocast). Scoring
is NumPy and scikit-learn code and uses no GPU. No timings are reported here.

## Headline (preregistered primary rule: nested inner-fold threshold)

| measure | value |
|---|---|
| seizures detected | 27/33 = 0.82 (Wilson 95% 0.66-0.91; patient bootstrap 0.62-0.97) |
| false-positive flags | 40 in 3.73 interictal h = 10.7/h (Poisson 95% 7.7-14.6; patient bootstrap 4.1-14.9) |
| delay vs clinical onset | median 6 s (IQR -32 to 17) |
| delay vs EEG onset | median 13 s (IQR -22 to 38) |
| per-second AUROC, held-out patient | mean 0.68 (range 0.24-0.98) |

Secondary rule (fixed threshold 0.5): 33/33 detected (Wilson 0.90-1.00), 51 false-positive flags in 3.73 h =
13.7/h (Poisson 10.2-18.0; patient bootstrap 8.6-15.9); median delay -22 s vs clinical onset (IQR -46 to 2),
i.e. flags usually start before clinical onset.

Compared with Detector A on the same 33 seizures and 3.73 h (`docs/detector_a_results.md`): Detector A detected
29/33 at 4.3 false-positive flags/h with mean per-second AUROC 0.78. The retrained Detector B detected 27/33 at
10.7/h with mean AUROC 0.68.

## How to read this

* The threshold search had no value on the 0.05 grid with at most 1 false-positive flag/h in any outer fold, so
  the preregistered fallback (0.95) applied everywhere. The 1/h target is not met on held-out patients.
* Interictal time is small (3.73 h) and concentrated in three patients (pat01 1.17 h, pat02 0.92 h, pat04
  0.50 h); 31 of the 40 false-positive flags come from pat01 and pat02. The flags/h estimate is wide.
* Per-second AUROC is below 0.5 for pat03, pat05, pat06 and pat09; it is 0.24 for pat05. With 14 patients and 33
  seizures these are descriptive numbers, not a performance claim.
* Missed with the nested rule: 1 of 2 seizures in pat02, the only one in pat04, 2 of 3 in pat08 and both in pat10.
* Video-only signal. No EEG/iEEG is used.
* The preregistration also lists the released VSViG-base weights scored on the same windows (a reference, not a
  held-out estimate, because those weights saw all 14 patients). That reference is not part of this document.

## Per-patient results, nested rule (threshold 0.95 in every fold)

| patient | thr | detected | false-positive flags | interictal h |
|---|---|---|---|---|
| pat01 | 0.95 | 2/2 | 20 | 1.17 |
| pat02 | 0.95 | 1/2 | 11 | 0.92 |
| pat03 | 0.95 | 2/2 | 3 | 0.19 |
| pat04 | 0.95 | 0/1 | 1 | 0.50 |
| pat05 | 0.95 | 3/3 | 0 | 0.01 |
| pat06 | 0.95 | 3/3 | 0 | 0.10 |
| pat07 | 0.95 | 2/2 | 1 | 0.13 |
| pat08 | 0.95 | 1/3 | 4 | 0.56 |
| pat09 | 0.95 | 3/3 | 0 | 0.11 |
| pat10 | 0.95 | 0/2 | 0 | 0.00 |
| pat11 | 0.95 | 3/3 | 0 | 0.02 |
| pat12 | 0.95 | 4/4 | 0 | 0.01 |
| pat13 | 0.95 | 1/1 | 0 | 0.01 |
| pat14 | 0.95 | 2/2 | 0 | 0.01 |

## Per-patient results, fixed threshold 0.5

| patient | thr | detected | false-positive flags | interictal h |
|---|---|---|---|---|
| pat01 | 0.5 | 2/2 | 20 | 1.17 |
| pat02 | 0.5 | 2/2 | 14 | 0.92 |
| pat03 | 0.5 | 2/2 | 3 | 0.19 |
| pat04 | 0.5 | 1/1 | 4 | 0.50 |
| pat05 | 0.5 | 3/3 | 0 | 0.01 |
| pat06 | 0.5 | 3/3 | 0 | 0.10 |
| pat07 | 0.5 | 2/2 | 2 | 0.13 |
| pat08 | 0.5 | 3/3 | 8 | 0.56 |
| pat09 | 0.5 | 3/3 | 0 | 0.11 |
| pat10 | 0.5 | 2/2 | 0 | 0.00 |
| pat11 | 0.5 | 3/3 | 0 | 0.02 |
| pat12 | 0.5 | 4/4 | 0 | 0.01 |
| pat13 | 0.5 | 1/1 | 0 | 0.01 |
| pat14 | 0.5 | 2/2 | 0 | 0.01 |

## Per-second AUROC, held-out patient

| patient | AUROC |
|---|---|
| pat01 | 0.88 |
| pat02 | 0.624 |
| pat03 | 0.462 |
| pat04 | 0.902 |
| pat05 | 0.24 |
| pat06 | 0.415 |
| pat07 | 0.812 |
| pat08 | 0.525 |
| pat09 | 0.382 |
| pat10 | 0.98 |
| pat11 | 0.834 |
| pat12 | 0.886 |
| pat13 | 0.839 |
| pat14 | 0.662 |

Pooled with Detector A in a noisy-OR fusion: `docs/fusion_ab_results.md`.
