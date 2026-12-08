# Detector A (keypoint motion features + LightGBM): leave-one-patient-out results

Run: 2026-10-25 ~22:20 PT, after the preregistration in `docs/detector_a_preregistration.md` (20:53 PT).
Data: WU-SAHZU EMU video set (14 patients; 35 of the 37 recordings used, see Deviations; 33 labelled seizures, 3.73 h of interictal video).
Keypoints: `src/batch_extract.py` (RTMPose via rtmlib, 6 samples/s). Code: `python -m src.detector_a.lopo`.

## Headline (preregistered primary rule: nested inner-LOPO threshold)

| measure | value |
|---|---|
| seizures detected | 29/33 = 0.88 (Wilson 95% 0.73-0.95; patient bootstrap 0.77-0.97) |
| false-positive flags | 16 in 3.73 interictal h = 4.3/h (Poisson 95% 2.5-7.0; patient bootstrap 1.5-6.8) |
| delay vs clinical onset | median 18 s (IQR 5 to 34) |
| delay vs EEG onset | median 28 s (IQR 13 to 50) |
| per-second AUROC, held-out patient | mean 0.78 (range 0.69-0.92) |

Detection window for the table above (the scoring code's window): a flagged segment counts if it overlaps
[clinical onset - 30 s, min(clinical onset + 120 s, recording end) + 60 s]. With the stricter onset-only window
[clinical onset - 30 s, clinical onset + 60 s] it is **26/33** (Wilson 95% 0.62-0.89), median delay 13 s vs
clinical onset, with the same 4.3 false-positive flags/h (see `docs/mcec_crosssite_results.md`). Flagging rule: 5 s trailing
mean at or above 0.95 for at least 3 s, flagged segments under 30 s apart merged.

Secondary rule (fixed threshold 0.5): 33/33 detected (Wilson 0.90-1.00), but 16.4 false-positive flags/h
(Poisson 12.5-21.0); median delay 1 s vs clinical onset.

Per-patient tables: `results/detector_a/RESULTS.md` (generated, kept out of the repo with the data).

## How to read this

* In every outer fold, no threshold on the 0.05 grid reached the inner-fold target of 1 false-positive flag/h,
  so the preregistered fallback (0.95) applied everywhere. The final all-patient model also uses 0.95.
  The 1/h target is not met on held-out patients (4.3/h).
* Interictal time is small (3.73 h) and concentrated in three patients (pat01 1.17 h, pat02 0.92 h,
  pat04 0.50 h); 11 of 16 false-positive flags come from pat01 and pat02. The FA/h estimate is therefore wide,
  and most patients contribute almost no interictal time.
* Many videos start shortly before onset, so the 30 s pre-onset tolerance makes early detections easy to
  count. Recall on this set is optimistic compared with continuous monitoring.
* Missed seizures (nested rule): pat04 Sz1, pat08 (1 of 3), pat10 (1 of 2), pat12 (1 of 4).
* Video-only signal. No EEG/iEEG is used by Detector A.

## Deviations from the preregistration

1. Band powers use 0.5-1.5 Hz and 1.5-3 Hz instead of 3-8 Hz (a 3-8 Hz band is above Nyquist at 6 samples/s).
   This was recorded before scoring.
2. `pat05_Sz4PG` was excluded because Label.xlsx has no row for it (unlabelled video, as with
   `pat04_no-Sz2P`). This was found when the scorer first ran, before any results were seen.

No parameters were changed after scoring.

## Per-seizure-type breakdown (exploratory, added 2026-12-07)

Added as a follow-up after a request for a breakdown by seizure type. It reuses the saved leave-one-patient-out
results (`results/detector_a/lopo_rows.json` and `oof_probs.npz`, kept out of the repo with the data); nothing
was retrained and no threshold or scoring rule changed. The false-positive-flag figures above are unchanged.
Script: `python -m src.detector_a.seizure_type_breakdown --rows <lopo_rows.json> --oof <oof_probs.npz> --labels <Label.xlsx>`.

**Label source.** Column "Seizure Type" of the WU-SAHZU-EMU-Video `Label.xlsx`. The column is filled on each
patient's first row only, so I forward-filled it within each patient. The dataset page
(https://huggingface.co/datasets/xuyankun/WU-SAHZU-EMU-Video) defines P as a partial (focal) seizure and PG as a
partial-to-generalized seizure. The type in `Label.xlsx` agrees with the suffix of every video file name
(`Sz1P`, `Sz1PG`). No patient has both types. No seizure is unlabelled or ambiguous on type, and the two
excluded videos (`pat04_no-Sz2P`, `pat05_Sz4PG`, see Deviations) are not counted.

**Small n.** These are counts from 33 seizures in 14 patients, with 7 patients per type and 1 to 4 seizures per
patient. The counts are too small to compare seizure types, and they are not a clinical performance claim.

### Counts (nested rule, counts only)

| seizure type (Label.xlsx "Seizure Type") | patients | seizures | detected, code window | missed, code window | detected, onset-only window | missed, onset-only window |
|---|---|---|---|---|---|---|
| P, partial (focal) | 7 (pat04, pat06, pat08, pat09, pat10, pat11, pat12) | 19 | 15 | 4 | 14 | 5 |
| PG, partial to generalized | 7 (pat01, pat02, pat03, pat05, pat07, pat13, pat14) | 14 | 14 | 0 | 12 | 2 |
| all (14 patients) | 14 | 33 | 29 | 4 | 26 | 7 |

Code window: [clinical onset - 30 s, min(clinical onset + 120 s, recording end) + 60 s], the scoring code's window.
Onset-only window: [clinical onset - 30 s, clinical onset + 60 s].

Check against the totals above: code window 15 + 14 = 29 detected and 4 + 0 = 4 missed, matching 29/33.
Onset-only window 14 + 12 = 26 detected and 5 + 2 = 7 missed, matching 26/33.

Seizures per patient: P: pat04 1, pat06 3, pat08 3, pat09 3, pat10 2, pat11 3, pat12 4.
PG: pat01 2, pat02 2, pat03 2, pat05 3, pat07 2, pat13 1, pat14 2.

### Missed seizures

| seizure type | missed, code window | missed, onset-only window | detected in code window, missed in onset-only window |
|---|---|---|---|
| P, partial (focal) | 4 (pat04_Sz1P, pat08_Sz3P, pat10_Sz2P, pat12_Sz3P) | 5 (pat04_Sz1P, pat08_Sz2P, pat08_Sz3P, pat10_Sz2P, pat12_Sz3P) | 1 (pat08_Sz2P) |
| PG, partial to generalized | 0 | 2 (pat05_Sz1PG, pat14_Sz1PG) | 2 (pat05_Sz1PG, pat14_Sz1PG) |
| all | 4 | 7 | 3 |

The four seizures missed in the code window had no flagged segment anywhere in the recording.

### Recording edges

| seizure type | clinical onset < 30 s after recording start | recording ends before the code window end | recording ends before clinical onset + 60 s (onset window end) |
|---|---|---|---|
| P, partial (focal) | 6 (pat10_Sz1P, pat10_Sz2P, pat12_Sz1P, pat12_Sz2P, pat12_Sz3P, pat12_Sz4P) | 14 (pat04_Sz1P, pat06_Sz1P, pat08_Sz2P, pat08_Sz3P, pat09_Sz1P, pat09_Sz3P, pat10_Sz1P, pat10_Sz2P, pat11_Sz1P, pat11_Sz2P, pat11_Sz3P, pat12_Sz2P, pat12_Sz3P, pat12_Sz4P) | 6 (pat04_Sz1P, pat10_Sz1P, pat10_Sz2P, pat11_Sz3P, pat12_Sz2P, pat12_Sz3P) |
| PG, partial to generalized | 5 (pat03_Sz1PG, pat03_Sz2PG, pat05_Sz1PG, pat05_Sz2PG, pat05_Sz3PG) | 12 (pat01_Sz1PG, pat02_Sz1PG, pat02_Sz2PG, pat03_Sz1PG, pat03_Sz2PG, pat05_Sz1PG, pat05_Sz2PG, pat05_Sz3PG, pat07_Sz2PG, pat13_Sz1PG, pat14_Sz1PG, pat14_Sz2PG) | 1 (pat13_Sz1PG) |
| all | 11 | 26 | 7 |

Of the four seizures missed in the code window, two (pat10_Sz2P, pat12_Sz3P) have clinical onset less than 30 s
after the recording start, and all four are in recordings that end before the code window end.

`Label.xlsx` has no clinical end or seizure duration, so short-duration seizures cannot be flagged from the labels.

## Artifacts

* `detector_a_all.txt` / `detector_a_all.json`: LightGBM model trained on all 14 patients plus threshold 0.95
  and the feature list (used by `src/run_seizure_demo.py --detector-a`). Kept outside the repo.
