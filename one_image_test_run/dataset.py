import importlib.util
from pathlib import Path
import shutil

import numpy as np


NAME = "LAION-fMRI"
SUBJECT = "sub-01"
# Predict z from laionEVC and c from laionventral (LAION_dataloader_pipeline/make_sd_inputs.py:30–32).
ROIS = ("laionEVC", "laionventral")
LOADER = "LAION_dataloader_pipeline"
DEFAULT_DATA = Path(LOADER) / "laion_fmri_data"
CHECKPOINT_SHA256 = "fe4efff1e174c627256e44ec2991ba279b3816e364b49f9be2abc0b3ff3f8556"


# Collect LAION-fMRI and local SD paths for the loader and generator.
def configure(parser, repo):
    parser.add_argument("--data", type=Path, default=repo / DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sd-dir", type=Path, required=True)


# Link --data into a temporary copy of the LAION loader to isolate its outputs.
def prepare(root, args):
    data = args.data.expanduser().resolve()
    if not data.is_dir():
        raise FileNotFoundError(f"Missing LAION-fMRI data directory: {data}")
    loader = root / LOADER
    loader.mkdir()
    for name in ("laion_common.py", "make_subjmri.py", "img2feat_sd.py", "make_subjstim.py"):
        shutil.copyfile(Path(__file__).resolve().parents[1] / LOADER / name, loader / name)
    (root / DEFAULT_DATA).symlink_to(data, target_is_directory=True)
    derived = loader / "derived"
    return loader, derived / "mrifeat" / SUBJECT, derived / "feat", ["--rois", *ROIS]


# Reject incomplete trial or stimulus tables before matching images to beta volumes.
def _read(path, columns, sep=","):
    import pandas as pd

    table = pd.read_csv(path, sep=sep)
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"{path.name} missing columns: {', '.join(missing)}")
    if table.empty or table[columns].isna().any().any():
        raise ValueError(f"{path.name} has empty or incomplete rows")
    return table


# Join the session TSV to stimulus metadata to assign every repeat to the same split.
def split(loader):
    data = loader / DEFAULT_DATA.name
    func = data / "derivatives" / "glmsingle-tedana" / SUBJECT / "ses-01" / "func"
    trials = _read(func / f"{SUBJECT}_ses-01_task-images_desc-SingletrialBetas_trials.tsv",
                   ["run", "beta_index", "label"], sep="\t")
    # TSV rows follow beta volume order. beta_index resets each run (make_subjmri.py:32–39).
    if not trials.run.is_monotonic_increasing or not np.array_equal(
            trials.beta_index, trials.groupby("run").cumcount()):
        raise ValueError("Invalid run order or beta_index in ses-01")

    meta = _read(data / "stimuli/task-images_metadata.csv",
                 ["image_name", "dataset", "unique_or_shared"])
    names = meta.set_index("image_name").index
    if not names.is_unique:
        raise ValueError("Duplicate image_name in LAION-fMRI metadata")
    # Match label to image_name. The CSV row indexes the HDF5 photo (laion_common.py:29–38,61–67).
    ids = names.get_indexer(trials.label)
    if (ids < 0).any():
        raise ValueError("Trial label missing from LAION-fMRI metadata")
    # Exclude OOD, then hold out all remaining shared images (laion_common.py:25–46).
    ids = ids[meta.dataset.to_numpy()[ids] != "OOD"]
    unique = np.unique(ids)
    if not meta.unique_or_shared.iloc[unique].isin(["shared", "unique"]).all():
        raise ValueError("Unknown unique_or_shared value in ses-01")
    test = meta.unique_or_shared.eq("shared").to_numpy(dtype=bool)
    return ids, unique, test[ids], test[unique]


# Load laion_common.py from this run so all lookups use the selected dataset.
def _common(loader):
    spec = importlib.util.spec_from_file_location("laion_common", loader / "laion_common.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    return lc


# Pair each HDF5 photo with its human captions to check both inputs before encoding.
def stimuli(loader, ids):
    lc = _common(loader)
    # Read task-images_stimuli.h5 and filter task-images_desc-captions.csv to source=human.
    # See LAION_dataloader_pipeline/laion_common.py:49–67.
    images = lc._images()
    with images.file:
        if len(images) != len(lc.metadata()):
            raise ValueError("LAION-fMRI image and metadata counts differ")
        for item in ids:
            stim = int(item)
            if not 0 <= stim < len(images):
                raise ValueError(f"Invalid LAION-fMRI image index: {stim}")
            try:
                captions = lc.captions(stim)
            except KeyError as error:
                raise ValueError(f"Missing human captions for image {stim}") from error
            if not captions or not all(isinstance(s, str) and s.strip() for s in captions):
                raise ValueError(f"Invalid human captions for image {stim}")
            yield stim, lc.image(stim), captions


# Look up the selected metadata row to record the image name and source dataset.
def describe(loader, stim):
    row = _common(loader).metadata().iloc[int(stim)]
    return dict(stimulus_id=int(stim), image_name=str(row.image_name), source=str(row.dataset))


# Compare NIfTI grid sizes so the ROI and R² masks fit the session betas.
def check_mri(data):
    import nibabel as nib
    from laion_fmri import _paths

    # The LAION-fMRI package defines the beta, R² and ROI paths (laion_fmri/_paths.py:24–154).
    beta = nib.load(_paths.betas_path(data, SUBJECT, "ses-01"))
    paths = [_paths.r2mean_path(data, SUBJECT)]
    paths.extend(_paths.roi_mask_path(data, SUBJECT, roi) for roi in ROIS)
    for path in paths:
        if nib.load(path).shape[:3] != beta.shape[:3]:
            raise ValueError(f"Incompatible MRI grid: {path}")
