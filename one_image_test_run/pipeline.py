import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

import dataset


REPO = Path(__file__).resolve().parents[1]
Z = "init_latent"
C = "c"
SHAPES = {"z": (1, 4, 40, 40), "c": (1, 77, 768), "unconditional": (1, 77, 768)}


# Hash files in chunks to verify large checkpoints and compare saved arrays.
def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Check tensor shapes and reject nonfinite values before passing predictions to SD.
def checked(value, shape, label):
    if np.asarray(value).dtype.kind not in "iuf":
        raise ValueError(f"{label}: expected real values")
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label}: expected finite {shape}, got {array.shape}")
    return array


# Check the saved stimulus ID and tensors before replaying the NSD reconstruction.
def read_predictions(path):
    with np.load(path, allow_pickle=False) as data:
        if int(data["test_id"].item()) != 46003:
            raise ValueError("Expected 73KID 46003")
        return {key: checked(data[key], shape, key) for key, shape in SHAPES.items()}


# Check each trial’s image ID against the held-out set to prevent leakage across repeats.
def split_info(rows):
    ids, unique, test, held = rows
    if (ids.ndim != 1 or unique.ndim != 1 or test.dtype != bool or held.dtype != bool
            or ids.shape != test.shape or unique.shape != held.shape):
        raise ValueError("Invalid trial/image axes")
    np.testing.assert_array_equal(np.unique(ids), np.sort(unique))
    np.testing.assert_array_equal(test, np.isin(ids, unique[held]))
    if (~test).sum() < 5 or not held.any():
        raise ValueError("Need five training trials and at least one held-out image")
    return dict(trials=len(ids), unique_images=len(unique), training_trials=int((~test).sum()),
                test_trials=int(test.sum()), test_images=int(held.sum()), overlap=0)


# Stage the authors' scripts beside the NSD loader to compare both on the same split.
def prepare(root, args, report):
    utils = root / "codes/utils"
    utils.mkdir(parents=True)
    for name in ("ridge.py", "make_subjstim.py"):
        shutil.copyfile(REPO / "codes/utils" / name, utils / name)
    (utils / "nsd_access").symlink_to(REPO / "codes/utils/nsd_access", target_is_directory=True)
    loader, mri, feat, options = dataset.prepare(root, args)
    rows = dataset.split(loader)
    report["split"] = split_info(rows)
    report["selected"] = dataset.describe(loader, int(rows[1][rows[3]][0]))
    return utils, loader, mri, feat, options, rows


# Run each script from its own directory so its relative data paths resolve.
def command(script, out, report, *options):
    argv = [sys.executable, "-B", script.name, "--subject", dataset.SUBJECT, *options]
    entry = dict(script=script.parent.name + "/" + script.name, argv=argv)
    report["commands"].append(entry)
    start = time.monotonic()
    with (out / "commands.log").open("a") as log:
        print(entry, file=log, flush=True)
        result = subprocess.run(argv, cwd=script.parent, stdout=log, stderr=subprocess.STDOUT)
    entry.update(exit=result.returncode, seconds=round(time.monotonic() - start, 3))
    if result.returncode:
        raise RuntimeError(f"{script.name} failed, see {out / 'commands.log'}")


# Compare image or cache IDs with the split to catch missing or reordered inputs.
def check_images(images, unique):
    found = [stim for stim, _, _ in images]
    np.testing.assert_array_equal(found, unique)
    return len(found)


# Expose --sd-dir at the path img2feat_sd.py expects for local VAE and CLIP weights.
def extract(loader, sd_dir, run):
    local = loader / "CompVis/stable-diffusion-v1-4"
    local.parent.mkdir()
    local.symlink_to(sd_dir, target_is_directory=True)
    # The VAE encodes each photo as z. Average CLIP embeddings over its captions for c (§3.2).
    # See NSD_dataloader_pipeline/img2feat_sd.py:73–87.
    run(loader / "img2feat_sd.py", "--seed", "42")


# Match feature rows to trial and image IDs to check the loader against the authors' output.
def align(loader, feat, rows, target, run):
    ids, unique, test, held = rows
    for mode, keys, mask in (("each", ids, test), ("ave", unique, held)):
        options = ("--featname", target, "--use_stim", mode)
        utils = loader.parent / "codes/utils"
        flags = loader.parent / "mrifeat" / dataset.SUBJECT / f"{dataset.SUBJECT}_stims_tridx.npy"
        # Use codes/utils/make_subjstim.py as the reference.
        run(utils / "make_subjstim.py", *options)
        np.testing.assert_array_equal(np.load(flags), ~mask)
        flags.unlink()
        hashes = {}
        for part in ("tr", "te"):
            path = feat / "subjfeat" / f"{dataset.SUBJECT}_{mode}_{target}_{part}.npy"
            hashes[part] = sha256(path)
            path.unlink()
        run(loader / "make_subjstim.py", *options)
        np.testing.assert_array_equal(np.load(flags), ~mask)
        for part, select in (("tr", ~mask), ("te", mask)):
            path = feat / "subjfeat" / f"{dataset.SUBJECT}_{mode}_{target}_{part}.npy"
            if sha256(path) != hashes[part]:
                raise ValueError(f"Mismatch with original make_subjstim.py: {path.name}")
            matrix = np.load(path, mmap_mode="r")
            selected = keys[select]
            if len(matrix) != len(selected) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid rows in {path.name}")
            for row, stim in zip(matrix, selected):
                np.testing.assert_array_equal(row, np.load(feat / target / f"{stim:06}.npy"))


# Fit RidgeCV on ROI betas and score the predicted z or c against held-out targets.
def predict(utils, feat, mri, target, roi, rows, out, run, width, block):
    subject = dataset.SUBJECT
    # Train on single trials and test on mean betas per image (§3.1, codes/utils/ridge.py:65–73).
    files = [feat / "subjfeat" / f"{subject}_{mode}_{target}_{part}.npy"
             for mode, part in (("each", "tr"), ("ave", "te"))]
    for path in files:
        path.rename(path.with_suffix(".full"))
    train, test = [np.load(p.with_suffix(".full"), mmap_mode="r") for p in files]
    for y, part, expected in ((train, "tr", (~rows[2]).sum()), (test, "ave_te", rows[3].sum())):
        x = np.load(mri / f"{subject}_{roi}_betas_{part}.npy", mmap_mode="r")
        if (x.ndim != 2 or not x.shape[1] or len(x) != expected or not np.isfinite(x).all()
                or y.shape != (expected, width)):
            raise ValueError(f"{target} {part}: X={x.shape}, Y={y.shape}")
    scores = np.empty(test.shape, dtype=np.float32)
    name = f"{subject}_{roi}_scores_{target}.npy"
    output = utils.parents[1] / "decoded" / subject / name
    for start in range(0, width, block):
        cols = slice(start, min(start + block, width))
        for path, matrix in zip(files, (train, test)):
            np.save(path, matrix[:, cols])
        # ridge.py predicts from test betas and uses test targets only for scoring (codes/utils/ridge.py:72–82).
        run(utils / "ridge.py", "--target", target, "--roi", roi)
        scores[:, cols] = checked(np.load(output), scores[:, cols].shape, name)
        output.unlink()
    np.save(out / name, scores)
    correlations = np.array([np.corrcoef(a, b)[0, 1] for a, b in zip(scores, test)])
    if not np.isfinite(correlations).all():
        raise ValueError(f"Undefined correlation for {target}")
    np.save(out / f"{target}_pearson.npy", correlations)
    return scores, dict(shape=list(scores.shape), finite_rows=len(scores), voxels=x.shape[1],
                        mean_pearson=float(correlations.mean()), target_batch=block,
                        sha256=sha256(out / name))


# Fit both decoders on session 01 and pair their first test predictions for reconstruction.
def fit(root, args, device, out, report):
    import model

    # Log each loader and regression command so failures can be traced to a specific step.
    def run(script, *opts):
        command(script, out, report, *opts)

    utils, loader, mri, feat, options, rows = prepare(root, args, report)
    ids, unique, test, held = rows
    # The loader selects voxels from betas_session01.hdf5 using the streams atlas.
    # See NSD_dataloader_pipeline/make_subjmri.py:48–74.
    run(loader / "make_subjmri.py", "--sessions", "1", *options)
    for suffix, expected in (("stims", ids), ("stims_ave", unique)):
        np.testing.assert_array_equal(np.load(mri / f"{dataset.SUBJECT}_{suffix}.npy"), expected)
    np.savez(out / "split.npz", train=ids[~test] + 1, test=unique[held] + 1)

    if args.cache_root:
        dataset.audit(args.cache_root, mri, rows)
        report["beta_controls_matched"] = 8
        for target in (Z, C):
            (feat / target).mkdir(parents=True)
        for stim, z, c in dataset.from_cache(args.cache_root, unique):
            np.save(feat / Z / f"{stim:06}.npy", z)
            np.save(feat / C / f"{stim:06}.npy", c)
        report["checked_images"] = len(unique)
        empty = dataset.empty_prompt(args.cache_root)
    else:
        report["checked_images"] = check_images(dataset.stimuli(loader, unique), unique)
        extract(loader, args.sd_dir, run)
        empty = model.empty_prompt(args.sd_dir, device)
    values = {}
    # z is 4×40×40 and c is 77×768 (codes/diffusion_sd1/diffusion_decoding.py:155–158,182–186).
    # Process c in blocks of 4096 columns to limit memory use.
    targets = (("z", Z, 6400, 6400), ("c", C, 59136, 4096))
    for (key, target, width, block), roi in zip(targets, dataset.ROIS):
        align(loader, feat, rows, target, run)
        scores, report[key] = predict(utils, feat, mri, target, roi, rows, out, run, width, block)
        # Row 0 is the first shared image in presentation order (73KID 46003).
        values[key] = scores[0].reshape(SHAPES[key])
    values["unconditional"] = checked(empty, SHAPES["unconditional"], "unconditional")
    return values
