"""Stage 4b for LAION-fMRI: per-image features -> Y rows aligned with the X rows of make_subjmri.

Adapted from NSD_dataloader_pipeline/make_subjstim.py. Change: test = shared images (metadata) instead of sharedix.
Output: {FEAT}/subjfeat/{subj}_{use_stim}_{featname}_{tr,te}.npy
"""
import argparse
import os

import numpy as np

import laion_common as lc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--featname", default="", help="init_latent or c")
    p.add_argument("--use_stim", default="", help="ave or each")
    p.add_argument("--subject", default="sub-01")
    opt = p.parse_args()
    subject, use_stim, featname = opt.subject, opt.use_stim, opt.featname

    stims = np.load(f'{lc.MRIFEAT}/{subject}/{subject}_{"stims_ave" if use_stim == "ave" else "stims"}.npy')
    feats = np.stack([np.load(f'{lc.FEAT}/{featname}/{s:06}.npy') for s in stims])
    te = lc.is_test(stims)

    savedir = f'{lc.FEAT}/subjfeat/'
    os.makedirs(savedir, exist_ok=True)
    np.save(f'{savedir}/{subject}_{use_stim}_{featname}_tr.npy', feats[~te])
    np.save(f'{savedir}/{subject}_{use_stim}_{featname}_te.npy', feats[te])
    print(featname, use_stim, 'tr', feats[~te].shape, 'te', feats[te].shape)


if __name__ == "__main__":
    main()
