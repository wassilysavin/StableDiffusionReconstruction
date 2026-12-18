"""Audit existing sub-01/ses-01 LAION-fMRI arrays without running a loader or model."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np

from common import audit_betas, audit_features

SUBJECT, SESSION = "sub-01", "ses-01"
ROIS = ("laionEVC", "laionventral")


# Rebuild trial and stimulus axes directly from the session TSV and metadata CSV.
def split(data, report):
    import pandas as pd

    func = data / "derivatives/glmsingle-tedana" / SUBJECT / SESSION / "func"
    trials = pd.read_csv(func / f"{SUBJECT}_{SESSION}_task-images_desc-SingletrialBetas_trials.tsv",
                         sep="\t", usecols=["run", "beta_index", "label"])
    meta = pd.read_csv(data / "stimuli/task-images_metadata.csv",
                       usecols=["image_name", "dataset", "unique_or_shared"])
    if trials.empty or trials.isna().any().any() or meta[["image_name", "dataset"]].isna().any().any():
        raise ValueError("A trial, image name or dataset is missing.")
    if not trials.run.is_monotonic_increasing or not np.array_equal(
            trials.beta_index, trials.groupby("run").cumcount()):
        raise ValueError("The run or beta_index values are out of order in trials.tsv.")
    # Metadata row numbers index HDF5 photos. Trial positions index NIfTI volumes.
    names = pd.Index(meta.image_name)
    if not names.is_unique:
        raise ValueError("Duplicate image_name in the metadata.")
    raw = names.get_indexer(trials.label)
    if np.any(raw < 0):
        raise ValueError("A trial label has no matching image_name in the metadata.")
    keep = meta.dataset.to_numpy()[raw] != "OOD"
    ids = raw[keep]
    unique = np.unique(ids)
    if not meta.unique_or_shared.iloc[unique].isin(["unique", "shared"]).all():
        raise ValueError("An image has neither a shared nor a unique label.")
    shared = meta.unique_or_shared.eq("shared").to_numpy(dtype=bool)
    test, heldout = shared[ids], shared[unique]
    if not heldout.any() or not (~test).any():
        raise ValueError("The training or test set is empty after OOD exclusion.")
    report["counts"] = dict(raw=len(raw), excluded=int((~keep).sum()), trials=len(ids),
                            unique_images=len(unique), training_trials=int((~test).sum()),
                            test_trials=int(test.sum()), test_images=int(heldout.sum()))
    return keep, (ids, unique, test, heldout)


# Compare retained trial multiplicities and both ID orders before trusting any row joins.
def verify_ids(mri, ids, unique, test, heldout, report):
    actual = np.load(mri / f"{SUBJECT}_stims.npy", allow_pickle=False)
    averaged = np.load(mri / f"{SUBJECT}_stims_ave.npy", allow_pickle=False)
    if any(x.ndim != 1 or x.dtype.kind not in "iu" for x in (actual, averaged)):
        raise ValueError("Expected one-dimensional arrays of integer IDs.")
    expected, saved = Counter(ids), Counter(actual)
    missing = sum((expected - saved).values())
    extra = sum((saved - expected).values())
    n = report["counts"]["raw"]
    report["checks"]["ood"] = dict(matched=max(0, n - missing - extra), total=n)
    report["notes"]["ood"] = f"Missing trials · {missing}. Extra trials · {extra}."
    if missing or extra:
        report["errors"]["ood"] = "The trials differ from the expected set after OOD exclusion."
    if actual.shape != ids.shape or not np.array_equal(averaged, unique):
        raise ValueError("Check the shape of stims and the ID order in stims_ave.")
    report["counts"]["overlap"] = len(np.intersect1d(actual[~test], averaged[heldout]))
    matches = int((actual == ids).sum())
    report["checks"]["order"] = dict(matched=matches, total=len(ids))
    if matches != len(ids):
        raise ValueError("After OOD exclusion, the order in stims differs from trials.tsv.")


# Reproduce laion_fmri/io.py:10–32 on the beta grid. NaNs are outside the mask.
def read_mask(path, beta):
    import nibabel as nib

    image = nib.load(path)
    if image.shape[:3] != beta.shape[:3] or not np.allclose(image.affine, beta.affine, atol=1e-4):
        raise ValueError(f"Voxel grid differs from the β grid in {path.name}")
    mask = np.asarray(image.dataobj).reshape(beta.shape[:3])
    return ~np.isnan(mask) & (mask != 0)


# Read each original volume once for both ROIs. Only filenames come from laion_fmri.
def controls(data, keep, report):
    import nibabel as nib
    from laion_fmri import _paths

    beta = nib.load(_paths.betas_path(data, SUBJECT, SESSION), keep_file_open=True)
    if len(beta.shape) != 4 or beta.shape[3] != len(keep):
        raise ValueError("The number of NIfTI volumes differs from the row count in trials.tsv.")
    if (beta.dataobj.slope, beta.dataobj.inter) != (1, 0):
        report["notes"]["betas"] = "The NIfTI file uses scaling. If values differ, check scl_slope and scl_inter."
    brain = read_mask(_paths.r2mean_path(data, SUBJECT), beta)
    masks = {roi: brain & read_mask(_paths.roi_mask_path(data, SUBJECT, roi), beta) for roi in ROIS}
    arrays = {roi: np.empty((keep.sum(), mask.sum()), dtype=np.float32) for roi, mask in masks.items()}
    for row, volume in enumerate(np.flatnonzero(keep)):
        values = np.asarray(beta.dataobj[..., int(volume)])
        for roi, mask in masks.items():
            arrays[roi][row] = values[mask]
    # make_subjmri.py:53–59 drops NaN voxels only after filtering out OOD trials.
    for roi, matrix in arrays.items():
        valid = matrix[:, ~np.isnan(matrix).any(axis=0)]
        if not valid.shape[1] or not np.isfinite(valid).all():
            raise ValueError(f"No valid reference β matrix for {roi}")
        yield roi, valid


# Stop on broken ID axes. Beta and feature checks use independent files after that.
def audit(data, derived, report):
    mri = derived / "mrifeat" / SUBJECT
    keep, rows = split(data, report)
    verify_ids(mri, *rows, report)
    try:
        audit_betas(report, mri, SUBJECT, controls(data, keep, report), *rows, approximate=True)
    except Exception as error:
        report["errors"]["betas"] = str(error)
    try:
        audit_features(report, derived / "feat", SUBJECT, *rows)
    except Exception as error:
        report["errors"]["pairing"] = str(error)


# Keep stdout machine-readable so the dashboard can import redirected reports.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="laion_fmri_data directory")
    parser.add_argument("--derived", type=Path, required=True, help="derived directory")
    args = parser.parse_args()
    report = dict(kind="laion-audit-v1", subject=SUBJECT, session=1, counts={}, checks={}, notes={}, errors={})
    with redirect_stdout(sys.stderr):
        try:
            audit(args.data.expanduser(), args.derived.expanduser(), report)
        except Exception as error:
            report["errors"]["order"] = str(error)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return int(bool(report["errors"]) or any(c["matched"] != c["total"] for c in report["checks"].values()))


if __name__ == "__main__":
    sys.exit(main())
