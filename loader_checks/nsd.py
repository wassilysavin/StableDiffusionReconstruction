"""Audit NSD subj01 session 01 without running the loader or the model."""

import argparse
import csv
import json
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from scipy.io import loadmat

from common import audit_betas, audit_features


SUBJECT = "subj01"


# Check responses.tsv against the NSD schedule before using it as ground truth.
def reference(data):
    base = data / "nsddata"
    design = loadmat(base / "experiments/nsd/nsd_expdesign.mat")
    with (base / "ppdata/subj01/behav/responses.tsv").open(encoding="utf-8-sig") as src:
        trials = [(int(r["RUN"]), int(r["TRIAL"]), int(r["73KID"]))
                  for r in csv.DictReader(src, delimiter="\t")
                  if int(r["SESSION"]) == 1 and int(r["SUBJECT"]) == 1]
    keys = [t[:2] for t in trials]
    if len(keys) != 750 or keys != sorted(set(keys)):
        raise ValueError("Expected 750 trials in RUN, TRIAL order.")
    ids = np.array([t[2] for t in trials], dtype=np.int64)
    order = design["masterordering"].ravel()[:len(ids)].astype(np.intp) - 1
    if (order < 0).any() or not np.array_equal(ids, design["subjectim"][0, order]):
        raise ValueError("73KID values differ from the design in nsd_expdesign.mat.")
    # NSD make_subjmri.py:29–38 indexes from zero and preserves first appearance.
    unique = np.array(list(dict.fromkeys(ids)))
    test = np.isin(ids, design["sharedix"])
    held = np.isin(unique, design["sharedix"])
    if (len(unique), test.sum(), held.sum()) != (583, 62, 47) or unique[held][0] != 46003:
        raise ValueError("Unexpected sharedix split for subj01, session 01.")
    return ids - 1, unique - 1, test, held


# Verify both index files before comparing row-aligned betas and feature targets.
def audit(args, report):
    ids, unique, test, held = reference(args.data)
    observed = np.load(args.mri / "subj01_stims.npy")
    averaged = np.load(args.mri / "subj01_stims_ave.npy")
    if observed.dtype.kind not in "iu" or averaged.dtype.kind not in "iu":
        raise ValueError("IDs must be integers.")
    if observed.shape != ids.shape or not np.array_equal(averaged, unique):
        raise ValueError("Check the shape of stims and the ID order in stims_ave.")
    report["counts"] = dict(raw=len(ids), excluded=0, trials=len(ids), unique_images=len(unique),
                            training_trials=int((~test).sum()), test_trials=int(test.sum()),
                            test_images=int(held.sum()),
                            overlap=len(np.intersect1d(observed[~test], averaged[held])))
    matches = int((observed == ids).sum())
    report["checks"]["order"] = {"matched": matches, "total": len(ids)}
    if matches != len(ids):
        report["errors"]["order"] = "The order in stims differs from 73KID − 1."
        return
    try:
        # The independent streams extraction stores one-based IDs and unaveraged ROI rows.
        with np.load(args.control) as control:
            if not np.array_equal(control["stimulus_id_1based"], ids + 1):
                raise ValueError("The 73KID order in the reference archive differs from the trial log.")
            regions = ((roi, control[roi]) for roi in ("early", "ventral"))
            audit_betas(report, args.mri, SUBJECT, regions, ids, unique, test, held)
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile) as exc:
        report["errors"]["betas"] = str(exc)
    try:
        audit_features(report, args.features, SUBJECT, ids, unique, test, held)
    except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile) as exc:
        report["errors"]["pairing"] = str(exc)


# Keep stdout machine-readable for importing the report into the local table.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="nsd/")
    parser.add_argument("--control", type=Path, required=True, help="subj01_ses01_streams.npz")
    parser.add_argument("--mri", type=Path, required=True, help="mrifeat/subj01/")
    parser.add_argument("--features", type=Path, help="nsdfeat/ with init_latent, c and subjfeat")
    report = dict(kind="nsd-audit-v1", subject=SUBJECT, session=1,
                  counts={}, checks={}, notes={}, errors={})
    try:
        audit(parser.parse_args(), report)
    except (OSError, KeyError, ValueError, TypeError, IndexError, EOFError, BadZipFile) as exc:
        report["errors"]["order"] = str(exc)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(report["errors"]) or any(c["matched"] != c["total"] for c in report["checks"].values()))


if __name__ == "__main__":
    sys.exit(main())
