"""Stages 1-3 for LAION-fMRI: betas -> trial/image ids -> ROI voxels -> train/test (single + averaged).

Adapted from NSD_dataloader_pipeline/make_subjmri.py. Same outputs and file names:
{MRIFEAT}/{subj}/{subj}_{roi}_betas_{tr,te,ave_tr,ave_te}.npy, {subj}_stims.npy, {subj}_stims_ave.npy
NSD -> LAION changes:
- betas: nsda hdf5 (int16) -> laion_fmri streaming NIfTI read, masked inline (float32, % signal change)
- trial -> image: behavior 73KID -> trials.tsv label (image_name) -> metadata row id
- ROI: streams atlas -> laion ROI masks (laionEVC ~ early, laionventral ~ ventral, ...)
- split: sharedix -> metadata unique_or_shared == shared; OOD trials dropped
- NaN voxels (failed GLM fits) dropped
"""
import argparse
import os

import numpy as np
from laion_fmri.subject import Subject

import laion_common as lc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="sub-01")
    p.add_argument("--sessions", type=int, default=30, help="use ses-01..N")
    p.add_argument("--rois", nargs="*", default=lc.ROIS)
    opt = p.parse_args()
    subject = opt.subject
    sessions = [f"ses-{i:02d}" for i in range(1, opt.sessions + 1)]
    sub = Subject(subject, lc.LAION)
    n2i = lc.name_to_id()

    # trial -> image id, per session. Betas volumes are in acquisition order = trials.tsv row order
    # (sidecar json); beta_index restarts at 0 in every run.
    keep, stims_all = {}, []
    for ses in sessions:
        ti = sub.get_trial_info(session=ses)
        assert (ti.run.diff().fillna(0) >= 0).all()
        assert all((g.beta_index.values == np.arange(len(g))).all() for _, g in ti.groupby("run"))
        ids = ti.label.map(n2i).values.astype(int)
        keep[ses] = ~lc.is_excluded(ids)
        stims_all.append(ids[keep[ses]])
        print(ses, len(ti), 'trials,', int((~keep[ses]).sum()), 'excluded (OOD)')
    stims_all = np.concatenate(stims_all)
    stims_unique = np.unique(stims_all)
    test_all, test_unique = lc.is_test(stims_all), lc.is_test(stims_unique)

    savedir = f'{lc.MRIFEAT}/{subject}/'
    os.makedirs(savedir, exist_ok=True)
    np.save(f'{savedir}/{subject}_stims.npy', stims_all)
    np.save(f'{savedir}/{subject}_stims_ave.npy', stims_unique)
    print(f'trials {len(stims_all)} (test {test_all.sum()}), images {len(stims_unique)} (test {test_unique.sum()})')

    for roi in opt.rois:
        betas_roi = np.concatenate([
            sub.get_betas(ses, roi=roi, streaming=True, mask_source="rsquare")[keep[ses]]
            for ses in sessions])  # (trials, voxels)
        nan_vox = np.isnan(betas_roi).any(0)
        betas_roi = betas_roi[:, ~nan_vox]
        print(roi, betas_roi.shape, f'({nan_vox.sum()} NaN voxels dropped)')

        # Averaging for each stimulus (over its repeats)
        order = np.argsort(stims_all, kind="stable")
        bounds = np.searchsorted(stims_all[order], stims_unique)
        betas_roi_ave = np.add.reduceat(betas_roi[order], bounds, axis=0) / np.diff(np.append(bounds, len(order)))[:, None]

        np.save(f'{savedir}/{subject}_{roi}_betas_tr.npy', betas_roi[~test_all])
        np.save(f'{savedir}/{subject}_{roi}_betas_te.npy', betas_roi[test_all])
        np.save(f'{savedir}/{subject}_{roi}_betas_ave_tr.npy', betas_roi_ave[~test_unique].astype('float32'))
        np.save(f'{savedir}/{subject}_{roi}_betas_ave_te.npy', betas_roi_ave[test_unique].astype('float32'))


if __name__ == "__main__":
    main()
