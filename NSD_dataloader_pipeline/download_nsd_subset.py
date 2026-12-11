"""Download a small NSD subset into <repo>/nsd/ with the layout the repo scripts expect.

subj01, sessions 1..N betas (func1pt8mm, betas_fithrf_GLMdenoise_RR, hdf5),
behavior, expdesign, streams atlas, brainmask, only the images shown in those
sessions (sparse nsd_stimuli.hdf5), COCO captions.

Usage: python download_nsd_subset.py --sessions 3
NSD terms of use: https://naturalscenesdataset.org (data access agreement).
"""
import argparse
import os
import shutil
import subprocess
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pandas as pd

from httprange import open_remote

S3 = "https://natural-scenes-dataset.s3.amazonaws.com/"
COCO_ZIP = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "nsd"))


def fetch(rel):
    dst = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print("get", rel, flush=True)
    subprocess.run(["curl", "-sSfL", "-C", "-", "--retry", "20", "--retry-all-errors", "--retry-delay", "5", "--speed-limit", "10000", "--speed-time", "30", "-o", dst, S3 + rel], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="subj01")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    s = a.subject

    # small metadata
    for rel in [
        "nsddata/experiments/nsd/nsd_expdesign.mat",
        "nsddata/experiments/nsd/nsd_stim_info_merged.csv",
        f"nsddata/ppdata/{s}/behav/responses.tsv",
        f"nsddata/ppdata/{s}/func1pt8mm/roi/streams.nii.gz",
        f"nsddata/ppdata/{s}/func1pt8mm/roi/nsdgeneral.nii.gz",
        f"nsddata/ppdata/{s}/func1pt8mm/brainmask.nii.gz",
        "nsddata/freesurfer/fsaverage/label/streams.mgz.ctab",
        "nsddata/freesurfer/fsaverage/label/nsdgeneral.mgz.ctab",
    ]:
        fetch(rel)

    # captions (extract 2 members from the COCO zip via range requests)
    ann = os.path.join(ROOT, "nsddata_stimuli/stimuli/nsd/annotations")
    os.makedirs(ann, exist_ok=True)
    z = zipfile.ZipFile(open_remote(COCO_ZIP))
    for split in ["train2017", "val2017"]:
        dst = os.path.join(ann, f"captions_{split}.json")
        if not os.path.exists(dst):
            print("get", dst, flush=True)
            with z.open(f"annotations/captions_{split}.json") as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)

    # images shown in the chosen sessions -> sparse local imgBrick (same indices as the 73k file)
    beh = pd.read_csv(os.path.join(ROOT, f"nsddata/ppdata/{s}/behav/responses.tsv"), sep="\t")
    ids = np.unique(beh.loc[beh.SESSION <= a.sessions, "73KID"].values - 1)  # 0-based
    stim = os.path.join(ROOT, "nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5")
    os.makedirs(os.path.dirname(stim), exist_ok=True)
    with h5py.File(stim, "a") as out:
        if "imgBrick" not in out:
            out.create_dataset("imgBrick", shape=(73000, 425, 425, 3), dtype="uint8",
                               chunks=(1, 425, 425, 3), compression="gzip", compression_opts=1)
            out.create_dataset("have", shape=(73000,), dtype=bool)
        have = out["have"][:]
        todo = [i for i in ids if not have[i]]
        print(f"images: {len(ids)} needed, {len(todo)} to fetch", flush=True)

        # remote imgBrick is contiguous uint8 starting at byte OFFSET: fetch each image as one range request
        url = S3 + "nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5"
        offset = h5py.File(open_remote(url), "r")["imgBrick"].id.get_offset()
        nbytes = 425 * 425 * 3

        def get(i):
            start = offset + int(i) * nbytes
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + nbytes - 1}"})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
                        return i, np.frombuffer(r.read(), np.uint8).reshape(425, 425, 3)
                except Exception:
                    if attempt == 4:
                        raise

        with ThreadPoolExecutor(a.workers) as ex:
            for n, (i, img) in enumerate(ex.map(get, todo)):
                out["imgBrick"][i] = img
                out["have"][i] = True
                if (n + 1) % 100 == 0:
                    print(f"  images {n + 1}/{len(todo)}", flush=True)

    # betas (large, resumable)
    for ses in range(1, a.sessions + 1):
        fetch(f"nsddata_betas/ppdata/{s}/func1pt8mm/betas_fithrf_GLMdenoise_RR/betas_session{ses:02d}.hdf5")
    print("done", flush=True)


if __name__ == "__main__":
    main()
