"""Paths + LAION-fMRI helpers shared by the loader scripts.

Image id = row index in stimuli/task-images_metadata.csv (row-aligned with task-images_stimuli.h5),
so downstream scripts keep NSD's integer `{id:06}.npy` convention.
"""
import io
import os
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
LAION = Path(HERE) / "laion_fmri_data"
OUT = f"{HERE}/derived"
MRIFEAT = f"{OUT}/mrifeat"    # NSD: <repo>/mrifeat
FEAT = f"{OUT}/feat"          # NSD: <repo>/nsdfeat
DECODED = f"{OUT}/decoded"    # NSD: <repo>/decoded

# NSD streams ROI -> LAION 'laion' ROI category
ROIS = ["laionEVC", "laionventral", "laionlateral", "laiondorsal", "laiongeneral"]
EXCLUDE = ["OOD"]  # held for the generalization step


@lru_cache(None)
def metadata():
    m = pd.read_csv(LAION / "stimuli/task-images_metadata.csv")
    m["id"] = np.arange(len(m))
    m["is_test"] = m.unique_or_shared == "shared"  # NSD equivalent of sharedix
    return m


@lru_cache(None)
def name_to_id():
    return dict(zip(metadata().image_name, metadata().id))


def is_test(ids):
    return metadata().is_test.values[np.asarray(ids)]


def is_excluded(ids):
    return metadata().dataset.isin(EXCLUDE).values[np.asarray(ids)]


@lru_cache(None)
def _captions():
    c = pd.read_csv(LAION / "stimuli/task-images_desc-captions.csv")
    c = c[c.source == "human"]  # NSD used human COCO captions
    return c.groupby("image_name").caption.apply(list).to_dict()


def captions(i):
    return _captions()[metadata().image_name.iloc[int(i)]]


@lru_cache(None)
def _images():
    return h5py.File(LAION / "stimuli/task-images_stimuli.h5", "r")["images"]


def image(i):
    """uint8 (H, W, 3). Non-OOD stimuli are RGB JPEGs, 1000x1000."""
    return np.array(Image.open(io.BytesIO(_images()[int(i)])).convert("RGB"))
