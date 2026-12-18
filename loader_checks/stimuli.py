"""Verify the stored stimuli before trusting cached feature vectors."""

import csv
from io import BytesIO
import json

import numpy as np


# Look up NSD through the COCO split and ID, and LAION through its metadata row.
def caption_ids(data, nsd, ids):
    if nsd:
        with (data / "nsddata/experiments/nsd/nsd_stim_info_merged.csv").open(encoding="utf-8-sig") as src:
            keys = {int(r["nsdId"]): (r["cocoSplit"], int(r["cocoId"])) for r in csv.DictReader(src)
                    if int(r["nsdId"]) in ids}
        found = set()
        for split in {pair[0] for pair in keys.values()}:
            if split not in ("train2017", "val2017"):
                raise ValueError(f"Unknown COCO split {split}")
            path = data / "nsddata_stimuli/stimuli/nsd/annotations" / f"captions_{split}.json"
            with path.open() as src:
                found.update((split, row["image_id"]) for row in json.load(src)["annotations"]
                             if str(row.get("caption") or "").strip())
    else:
        with (data / "stimuli/task-images_metadata.csv").open(encoding="utf-8-sig") as src:
            keys = {i: row["image_name"] for i, row in enumerate(csv.DictReader(src)) if i in ids}
        with (data / "stimuli/task-images_desc-captions.csv").open(encoding="utf-8-sig") as src:
            found = {row["image_name"] for row in csv.DictReader(src)
                     if row["source"] == "human" and (row["caption"] or "").strip()}
    return {i for i in ids if keys.get(i) in found}


# Check readable RGB arrays in imgBrick or JPEG payloads in the LAION HDF5 file.
def photo_ids(data, nsd, ids):
    import h5py
    from PIL import Image

    path = data / ("nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5" if nsd else "stimuli/task-images_stimuli.h5")
    with h5py.File(path, "r") as src:
        images = src["imgBrick" if nsd else "images"]
        for i in sorted(ids):
            if not 0 <= i < len(images) or (nsd and "have" in src and not src["have"][i]):
                continue
            if nsd:
                img = images[i]
                if img.ndim == 3 and img.shape[-1] == 3 and img.dtype == np.uint8 and img.size:
                    yield i
            else:
                with Image.open(BytesIO(images[i])) as img:
                    img.convert("RGB").load()
                yield i


# Missing raw files leave a check open even when the corresponding cache is complete.
def audit_stimuli(report, data, nsd, unique):
    ids = set(map(int, unique))
    for stage, lookup in (("captions", caption_ids), ("photos", photo_ids)):
        try:
            found = set(lookup(data, nsd, ids))
            report["checks"][stage] = dict(matched=len(found), total=len(ids))
            if ids - found:
                report["errors"][stage] = f"Missing data for ID {min(ids - found)}"
        except FileNotFoundError as exc:
            fallback = ("nsd_stimuli.hdf5" if nsd else "task-images_stimuli.h5") if stage == "photos" else "captions"
            report["notes"][stage] = f"File unavailable · {exc.filename or fallback}"
        except Exception as exc:
            report["errors"][stage] = str(exc)
