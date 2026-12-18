import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


NAME = "NSD"
SUBJECT = "subj01"
# Predict z from early visual cortex and c from ventral cortex (§3.3, NSD_dataloader_pipeline/run_pipeline.sh:12–13).
ROIS = ("early", "ventral")
LOADER = "NSD_dataloader_pipeline"
DEFAULT_DATA = Path("nsd")
CHECKPOINT_SHA256 = "fe4efff1e174c627256e44ec2991ba279b3816e364b49f9be2abc0b3ff3f8556"


# Accept paths for raw NSD data or a cache of precomputed features.
def configure(parser, repo):
    parser.add_argument("--data", type=Path, default=repo / DEFAULT_DATA)
    parser.add_argument("--cache-root", type=Path, help="Root containing data/ and runs/cvpr2023/ for the cached NSD session")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sd-dir", type=Path)


# Link --data into a temporary copy of the NSD loader to isolate its outputs.
def prepare(root, args):
    loader = root / LOADER
    loader.mkdir()
    for name in ("paths.py", "make_subjmri.py", "img2feat_sd.py", "make_subjstim.py"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / LOADER / name, loader / name)
    (root / DEFAULT_DATA).symlink_to(args.data.resolve(strict=True), target_is_directory=True)
    return loader, root / "mrifeat" / SUBJECT, root / "nsdfeat", []


# Match responses.tsv to nsd_expdesign.mat to keep each photo's repeats in one split.
def split(loader):
    from scipy.io import loadmat

    data = loader.parent / DEFAULT_DATA / "nsddata"
    design = loadmat(data / "experiments/nsd/nsd_expdesign.mat")
    with (data / "ppdata" / SUBJECT / "behav/responses.tsv").open(encoding="utf-8-sig") as src:
        trials = [(int(r["RUN"]), int(r["TRIAL"]), int(r["73KID"]))
                  for r in csv.DictReader(src, delimiter="\t")
                  if int(r["SESSION"]) == 1 and int(r["SUBJECT"]) == 1]
    keys = [t[:2] for t in trials]
    if len(keys) != 750 or keys != sorted(set(keys)):
        raise ValueError("Expected 750 ordered trials from subj01 session 01")
    ids = np.array([t[2] for t in trials], dtype=np.int64)
    # Check 73KIDs from responses.tsv against the order in nsd_expdesign.mat.
    order = design["masterordering"].ravel()[:len(ids)].astype(np.intp) - 1
    np.testing.assert_array_equal(ids, design["subjectim"][0, order], err_msg="NSD trial order")
    unique = np.array(list(dict.fromkeys(ids)))
    # Reserve sharedix images for testing (§3.1, codes/utils/make_subjmri.py:22–36,81–96).
    test = np.isin(ids, design["sharedix"])
    shared = np.isin(unique, design["sharedix"])
    # Counts come from subj01 session 01 in responses.tsv and sharedix in nsd_expdesign.mat.
    if (len(unique), (~test).sum(), test.sum(), shared.sum()) != (583, 688, 62, 47) or unique[shared][0] != 46003:
        raise ValueError("Unexpected NSD session 01 split or first test image")
    return ids - 1, unique - 1, test, shared


# Pair imgBrick photos with COCO captions to check both sources before feature extraction.
def stimuli(loader, ids):
    import h5py

    root = loader.parent / DEFAULT_DATA
    folder = root / "nsddata_stimuli/stimuli/nsd"
    ids = [int(s) for s in ids]
    needed = set(ids)
    # 73KID − 1 indexes imgBrick. Map nsdId to cocoId to find the matching captions.
    # See NSD_dataloader_pipeline/img2feat_sd.py:40–48,73–84.
    with (root / "nsddata/experiments/nsd/nsd_stim_info_merged.csv").open(encoding="utf-8-sig") as src:
        lookup = {int(r["nsdId"]): (r["cocoSplit"], int(r["cocoId"]))
                  for r in csv.DictReader(src) if int(r["nsdId"]) in needed}
    if set(lookup) != needed:
        raise ValueError("NSD metadata does not cover the requested images")
    captions = {key: [] for key in lookup.values()}
    for part in sorted({p for p, _ in captions}):
        if part not in ("train2017", "val2017"):
            raise ValueError(f"Unknown COCO split {part}")
        with (folder / "annotations" / f"captions_{part}.json").open() as src:
            for entry in json.load(src)["annotations"]:
                key = part, entry["image_id"]
                if key in captions:
                    captions[key].append(entry["caption"])
    with h5py.File(folder / "nsd_stimuli.hdf5", "r") as f:
        images = f["imgBrick"]
        have = f["have"][:] if "have" in f else None
        for s in ids:
            if not 0 <= s < len(images) or (have is not None and not have[s]):
                raise ValueError(f"Missing NSD photo, 73KID {s + 1}")
            texts = captions[lookup[s]]
            if not texts:
                raise ValueError(f"Missing captions, 73KID {s + 1}")
            yield s, images[s], texts


# Convert the loader index back to 73KID so the report matches responses.tsv.
def describe(loader, stim):
    return {"stimulus_id": int(stim), "73KID": int(stim) + 1}


# Read cached z.npy and c.npy to skip feature extraction.
def from_cache(cache_root, ids):
    # The VAE encodes photos as z and CLIP encodes their captions as c.
    cache = cache_root / "runs/cvpr2023/mac_features" / SUBJECT
    meta = json.loads((cache / "metadata.json").read_text())
    keys = np.load(cache / "stimulus_ids.npy")
    ready = np.load(cache / "ready.npy")
    digest = hashlib.sha256(keys.astype("<i4", copy=False).tobytes()).hexdigest()
    if (meta["seed"] != 42 or meta["checkpoint_sha256"] != CHECKPOINT_SHA256
            or meta["image_size"] != 320 or meta["captions"]["policy"] != "upstream-all"
            or SUBJECT not in meta["subjects"] or meta["stimulus_ids_sha256"] != digest):
        raise ValueError("Expected NSD-LOADER-01 SD 1.4 cache with seed 42 and all COCO captions")
    n = len(keys)
    if keys.shape != (n,) or ready.shape != (n,) or len(np.unique(keys)) != n:
        raise ValueError("Invalid feature cache index")
    # Convert one-based 73KIDs in stimulus_ids.npy to zero-based loader indices.
    index = {int(k) - 1: i for i, k in enumerate(keys) if ready[i]}
    z, c = (np.load(cache / name, mmap_mode="r") for name in ("z.npy", "c.npy"))
    if z.shape != (n, 4, 40, 40) or c.shape != (n, 77, 768):
        raise ValueError("Invalid SD 1.4 feature cache shapes")
    for s in map(int, ids):
        if s not in index:
            raise ValueError(f"Missing cached features, 73KID {s + 1}")
        i = index[s]
        if not (np.isfinite(z[i]).all() and np.isfinite(c[i]).all()):
            raise ValueError(f"Nonfinite cache entry, 73KID {s + 1}")
        yield s, z[i].reshape(-1), c[i].reshape(-1)


# Compare loader betas with an independent extraction to catch row or ROI mismatches.
def audit(cache_root, mri, rows):
    ids, unique, test, shared = rows
    # The control archive holds HDF5 betas masked with the streams atlas.
    with np.load(cache_root / "runs/cvpr2023/subj01_ses01_streams.npz") as control:
        np.testing.assert_array_equal(ids + 1, control["stimulus_id_1based"])
        for roi in ROIS:
            x = control[roi]
            avg = np.stack([x[ids == s].mean(axis=0) for s in unique])
            for suffix, expected in (("tr", x[~test]), ("te", x[test]),
                                     ("ave_tr", avg[~shared]), ("ave_te", avg[shared])):
                path = mri / f"{SUBJECT}_{roi}_betas_{suffix}.npy"
                np.testing.assert_array_equal(np.load(path), expected, err_msg=path.name)


# Reuse the pilot's CLIP embedding of empty text for unconditional guidance.
def empty_prompt(cache_root):
    # pilot_features.npz stores the empty prompt embedding under unconditional.
    with np.load(cache_root / "runs/cvpr2023/mac_pilot/pilot_features.npz") as data:
        return data["unconditional"]


# Check the HDF5 beta grid and streams labels before selecting visual cortex voxels.
def check_mri(data):
    import h5py
    import nibabel as nib

    folder = data / "nsddata_betas/ppdata/subj01/func1pt8mm/betas_fithrf_GLMdenoise_RR"
    labels = data / "nsddata/freesurfer/fsaverage/label/streams.mgz.ctab"
    atlas = nib.load(data / "nsddata/ppdata/subj01/func1pt8mm/roi/streams.nii.gz")
    with h5py.File(folder / "betas_session01.hdf5", "r") as file:
        if file["betas"].shape != (750, *atlas.shape[::-1]):
            raise ValueError("Incompatible beta and streams grids")
    names = {line.split()[1] for line in labels.read_text().splitlines() if line.strip()}
    if not set(ROIS).issubset(names):
        raise ValueError("Missing streams ROI")
