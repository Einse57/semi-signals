# Detector A + Detector B noisy-OR fusion: results

Preregistration: `docs/fusion_ab_preregistration.md` (addendum to `docs/vsvig_lopo_preregistration.md`), written
before any Detector B held-out or inner-fold probability had been produced. Code: `src/fusion.py`,
`src/detector_b/fusion_ab.py`. Research use only; not a medical device, not for clinical decisions.

Data and scoring are the same as in `docs/detector_a_results.md` and `docs/vsvig_lopo_results.md`: WU-SAHZU EMU
video set, 14 patients, 33 labelled seizures, 3.73 h of interictal video, video only. Per second,
p_F = 1 - (1 - p_A)(1 - p_B) on the unsmoothed leave-one-patient-out probabilities of Detector A and the
retrained Detector B; post-processing, windows and scoring are Detector A's. The nested threshold retrains
Detector A on the same 3 patient-grouped inner folds used for Detector B and applies the preregistered rule
(lowest threshold on the 0.05 grid with at most 1 false-positive flag/h, else 0.95).

Hardware: fusion and scoring are NumPy and scikit-learn code and use no GPU. Detector B was trained on one Windows PC
with an NVIDIA GeForce RTX 5060 Ti (see `docs/vsvig_lopo_results.md`). No timings are reported here.

## Result: fusion does not help

The preregistered criterion was: under the nested rule, fusion helps if it detects more seizures with
no higher false-positive flags/h, or has fewer flags/h with no fewer detections. **It does not help.** Fusion
detected 3 more seizures and raised the false-positive flag rate from 4.3/h to 10.7/h.

| nested rule | Detector A | Detector B (retrained) | A+B fused |
|---|---|---|---|
| seizures detected | 29/33 | 27/33 | 32/33 |
| false-positive flags (3.73 interictal h) | 16 = 4.29/h | 40 = 10.72/h | 40 = 10.72/h |
| mean per-second AUROC | 0.78 | 0.68 | 0.74 |

Fused minus Detector A: recall +0.091 (patient bootstrap 95% +0.000 to +0.182, 2000 resamples, seed 0);
false-positive flags/h +6.43 (patient bootstrap 95% +2.10 to +8.05). Fused-only figures: 32/33 detected (Wilson
95% 0.85-0.99; patient bootstrap 0.90-1.00); 40 false-positive flags = 10.72/h (Poisson 7.66-14.60; patient bootstrap
4.85-13.79); median delay 2 s vs clinical onset (IQR -27 to 12), 10 s vs EEG onset (IQR -18 to 27).

Secondary rule (fixed threshold 0.5): 33/33 detected, 51 false-positive flags = 13.67/h (Poisson 10.18-17.97;
patient bootstrap 7.41-21.03); median delay -34 s vs clinical onset (IQR -99 to -6), so flags usually start well
before clinical onset. Detector A at this threshold detected 33/33 at 16.4/h (`docs/detector_a_results.md`).

Per-second AUROC of the fused score is above Detector A's in 7 of 14 patients (pat01, pat04, pat07, pat10, pat11,
pat12, pat13) and below it in the other 7. With 33 seizures in 14 patients the intervals are wide.

## Per-patient results, nested rule

| patient | thr | detected | false-positive flags | interictal h |
|---|---|---|---|---|
| pat01 | 0.95 | 2/2 | 18 | 1.17 |
| pat02 | 0.95 | 2/2 | 11 | 0.92 |
| pat03 | 0.95 | 2/2 | 3 | 0.19 |
| pat04 | 0.95 | 0/1 | 1 | 0.50 |
| pat05 | 0.95 | 3/3 | 0 | 0.01 |
| pat06 | 0.95 | 3/3 | 0 | 0.10 |
| pat07 | 0.95 | 2/2 | 1 | 0.13 |
| pat08 | 0.95 | 3/3 | 6 | 0.56 |
| pat09 | 0.95 | 3/3 | 0 | 0.11 |
| pat10 | 0.95 | 2/2 | 0 | 0.00 |
| pat11 | 0.95 | 3/3 | 0 | 0.02 |
| pat12 | 0.95 | 4/4 | 0 | 0.01 |
| pat13 | 0.95 | 1/1 | 0 | 0.01 |
| pat14 | 0.95 | 2/2 | 0 | 0.01 |

## Per-patient results, fixed threshold 0.5

| patient | thr | detected | false-positive flags | interictal h |
|---|---|---|---|---|
| pat01 | 0.5 | 2/2 | 13 | 1.17 |
| pat02 | 0.5 | 2/2 | 14 | 0.92 |
| pat03 | 0.5 | 2/2 | 3 | 0.19 |
| pat04 | 0.5 | 1/1 | 16 | 0.50 |
| pat05 | 0.5 | 3/3 | 0 | 0.01 |
| pat06 | 0.5 | 3/3 | 0 | 0.10 |
| pat07 | 0.5 | 2/2 | 2 | 0.13 |
| pat08 | 0.5 | 3/3 | 3 | 0.56 |
| pat09 | 0.5 | 3/3 | 0 | 0.11 |
| pat10 | 0.5 | 2/2 | 0 | 0.00 |
| pat11 | 0.5 | 3/3 | 0 | 0.02 |
| pat12 | 0.5 | 4/4 | 0 | 0.01 |
| pat13 | 0.5 | 1/1 | 0 | 0.01 |
| pat14 | 0.5 | 2/2 | 0 | 0.01 |

## Per-second AUROC, held-out patient

| patient | Detector A | Detector B | A+B fused |
|---|---|---|---|
| pat01 | 0.765 | 0.88 | 0.93 |
| pat02 | 0.923 | 0.624 | 0.856 |
| pat03 | 0.831 | 0.462 | 0.535 |
| pat04 | 0.706 | 0.902 | 0.887 |
| pat05 | 0.748 | 0.24 | 0.324 |
| pat06 | 0.87 | 0.415 | 0.727 |
| pat07 | 0.759 | 0.812 | 0.842 |
| pat08 | 0.698 | 0.525 | 0.63 |
| pat09 | 0.686 | 0.382 | 0.467 |
| pat10 | 0.743 | 0.98 | 0.891 |
| pat11 | 0.718 | 0.834 | 0.825 |
| pat12 | 0.876 | 0.886 | 0.889 |
| pat13 | 0.721 | 0.839 | 0.847 |
| pat14 | 0.862 | 0.662 | 0.697 |

Other fusion rules, weights, max-fusion and delays as a criterion were not run; the preregistration labels any
such comparison exploratory.
