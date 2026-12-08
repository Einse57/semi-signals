"""Per-seizure-type counts for the saved Detector A leave-one-patient-out results.

Reads the saved LOPO rows (``results/detector_a/lopo_rows.json``), the saved held-out per-second
probabilities (``oof_probs.npz``, used only for each recording's length) and the dataset's
``Label.xlsx``. Nothing is retrained and no probabilities are recomputed: each saved event list is
re-scored with the scoring functions that produced the documented totals.

Seizure type: column "Seizure Type" of the WU-SAHZU-EMU-Video ``Label.xlsx``. The column is filled on
each patient's first row only, so it is forward-filled within the patient. The dataset page defines
P as a partial (focal) seizure and PG as a partial-to-generalized seizure. The suffix of each video
file name (``Sz1P``, ``Sz1PG``) is checked against it.

Counts only: no rates are printed.

    python -m src.detector_a.seizure_type_breakdown --rows <lopo_rows.json> --oof <oof_probs.npz> \
        --labels <Label.xlsx> [--out table.md]
"""
from __future__ import annotations
import argparse, json, re, sys
import numpy as np
import pandas as pd

from .labels import read_labels, video_key, second_labels
from .scoring import score_record

RULE = "nested"  # preregistered primary rule (nested inner-LOPO threshold)
DOCUMENTED = {"code": (29, 33), "onset": (26, 33)}  # detected/total in docs/detector_a_results.md
TYPE_NAME = {"P": "P, partial (focal)", "PG": "PG, partial to generalized"}


def onset_score(events, onset):
    """Onset-only window [clinical onset - 30 s, clinical onset + 60 s]; as in mcec_crosssite.onset_score."""
    for s, e in events:
        if onset is not None and s < onset + 60 and e > onset - 30:
            return 1
    return 0


def read_types(xlsx: str) -> dict:
    """{('pat01','Sz1'): 'P' | 'PG'} from the 'Seizure Type' column, forward-filled per patient."""
    df = pd.read_excel(xlsx, header=None)
    df.columns = ["pat", "type", "sz", "eeg", "clin"]
    df = df.iloc[1:]
    df["pat"] = df["pat"].ffill().str.lower()
    df["type"] = df["type"].ffill()
    return {(r.pat, r.sz): r.type for _, r in df.iterrows()}


def filename_type(stem: str) -> str | None:
    m = re.match(r"^Sz\d+([A-Za-z]*)$", stem)
    return m.group(1) if m and m.group(1) else None


def build(rows_json, oof_npz, xlsx, rule=RULE):
    d = json.load(open(rows_json))
    oof = np.load(oof_npz)
    lab = read_labels(xlsx)
    types = read_types(xlsx)
    out = []
    for r in [r for r in d["rows"] if r["rule"] == rule]:
        pat, stem = r["name"].split("_", 1)
        k = video_key(stem)
        if not k:
            continue  # seizure-free clip
        eeg, clin = lab[(pat, k)]
        n_sec = len(oof[r["name"]])
        y = second_labels(n_sec, eeg, clin)
        ev = [tuple(e) for e in r["events"]]
        code_tp = score_record(ev, y, clin, eeg)["tp"]
        if code_tp != r["tp"]:
            raise SystemExit(f"{r['name']}: re-scored tp {code_tp} != saved tp {r['tp']}")
        t = types[(pat, k)]
        out.append(dict(name=r["name"], pat=pat, type=t, fname_type=filename_type(stem),
                        n_sec=n_sec, clin=clin,
                        code_tp=code_tp, onset_tp=onset_score(ev, clin),
                        n_events=len(ev),
                        early_start=clin < 30,            # pre-onset 30 s tolerance cut by recording start
                        cut_code=min(clin + 120, n_sec) + 60 > n_sec,  # code window end min(clin+120,end)+60 after recording end
                        cut_onset=n_sec < clin + 60))     # onset window end cut by recording end
    return out


def summarize(recs):
    types = sorted({r["type"] for r in recs}, key=lambda t: (t != "P", t))
    lines = []
    lines.append("| seizure type (Label.xlsx \"Seizure Type\") | patients | seizures | detected, code window | missed, code window "
                 "| detected, onset-only window | missed, onset-only window |")
    lines.append("|---|---|---|---|---|---|---|")
    for t in types + ["all"]:
        R = recs if t == "all" else [r for r in recs if r["type"] == t]
        pats = sorted({r["pat"] for r in R})
        n = len(R); cd = sum(r["code_tp"] for r in R); od = sum(r["onset_tp"] for r in R)
        name = "all" if t == "all" else TYPE_NAME.get(t, t)
        if t == "all":
            name = f"all ({len(pats)} patients)"
            pats_s = str(len(pats))
        else:
            pats_s = f"{len(pats)} ({', '.join(pats)})"
        lines.append(f"| {name} | {pats_s} | {n} | {cd} | {n - cd} | {od} | {n - od} |")
    return lines


def _names(R, f, names=True):
    xs = [r["name"] for r in R if f(r)]
    return f"{len(xs)}" + (f" ({', '.join(xs)})" if xs and names else "")


def flags(recs):
    types = sorted({r["type"] for r in recs}, key=lambda t: (t != "P", t))
    groups = [(TYPE_NAME.get(t, t), [r for r in recs if r["type"] == t], True) for t in types] + [("all", recs, False)]
    lines = ["### Missed seizures (nested rule)", "",
             "| seizure type | missed, code window | missed, onset-only window | detected in code window, missed in onset-only window |",
             "|---|---|---|---|"]
    for name, R, nm in groups:
        lines.append("| " + " | ".join([
            name,
            _names(R, lambda r: not r["code_tp"], nm),
            _names(R, lambda r: not r["onset_tp"], nm),
            _names(R, lambda r: r["code_tp"] and not r["onset_tp"], nm),
        ]) + " |")
    lines += ["", "### Recording edges (all scored seizures)", "",
              "| seizure type | clinical onset < 30 s after recording start | recording ends before the code window end "
              "| recording ends before clinical onset + 60 s (onset window end) |",
              "|---|---|---|---|"]
    for name, R, nm in groups:
        lines.append("| " + " | ".join([
            name,
            _names(R, lambda r: r["early_start"], nm),
            _names(R, lambda r: r["cut_code"], nm),
            _names(R, lambda r: r["cut_onset"], nm),
        ]) + " |")
    return lines


def checks(recs):
    msgs = []
    for w, key in (("code", "code_tp"), ("onset", "onset_tp")):
        det = sum(r[key] for r in recs); n = len(recs)
        ok = (det, n) == DOCUMENTED[w]
        msgs.append(f"{w} window: per-type sum {det}/{n}; documented {DOCUMENTED[w][0]}/{DOCUMENTED[w][1]}: "
                    + ("match" if ok else "MISMATCH"))
    mism = [r["name"] for r in recs if r["fname_type"] != r["type"]]
    msgs.append("Label.xlsx type vs video file-name suffix: " + ("all agree" if not mism else "differ for " + ", ".join(mism)))
    bypat = {}
    for r in recs:
        bypat.setdefault(r["pat"], set()).add(r["type"])
    mixed = [p for p, s in bypat.items() if len(s) > 1]
    msgs.append("patients with more than one seizure type: " + ("none" if not mixed else ", ".join(mixed)))
    return msgs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", required=True, help="saved results/detector_a/lopo_rows.json")
    ap.add_argument("--oof", required=True, help="saved results/detector_a/oof_probs.npz (recording lengths)")
    ap.add_argument("--labels", required=True, help="WU-SAHZU-EMU-Video Label.xlsx")
    ap.add_argument("--rule", default=RULE)
    ap.add_argument("--out", help="write the markdown here instead of stdout")
    a = ap.parse_args(argv)
    recs = build(a.rows, a.oof, a.labels, a.rule)
    text = "\n".join(["### Counts", ""] + summarize(recs) + [""] + flags(recs)
                     + ["", "### Checks", ""] + [f"* {m}" for m in checks(recs)]) + "\n"
    if a.out:
        open(a.out, "w").write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
