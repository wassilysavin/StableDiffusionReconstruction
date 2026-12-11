"""Stage 4b: per-image features -> Y rows aligned with the X rows of make_subjmri.

Copy of codes/utils/make_subjstim.py. Changes marked # CHANGED.
--use_stim each: one row per trial (pairs with betas_tr/te); ave: one row per image (pairs with betas_ave_tr/te).
Input:  {NSDFEAT}/{featname}/{73k id:06}.npy (from img2feat_sd.py)
Output: {NSDFEAT}/subjfeat/{subj}_{use_stim}_{featname}_{tr,te}.npy
"""
import argparse
import os

import numpy as np
import scipy.io
from tqdm import tqdm

from paths import MRIFEAT, NSDFEAT, EXPDESIGN  # CHANGED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--featname", type=str, default='', help="init_latent or c")
    parser.add_argument("--use_stim", type=str, default='', help="ave or each")
    parser.add_argument("--subject", type=str, default=None, help="subj01 / subj02 / subj05 / subj07")
    opt = parser.parse_args()
    subject = opt.subject
    use_stim = opt.use_stim
    featname = opt.featname
    savedir = f'{NSDFEAT}/subjfeat/'
    featdir = f'{NSDFEAT}/{featname}/'

    nsd_expdesign = scipy.io.loadmat(EXPDESIGN)
    sharedix = nsd_expdesign['sharedix'] - 1

    if use_stim == 'ave':
        stims = np.load(f'{MRIFEAT}/{subject}/{subject}_stims_ave.npy')
    else:  # each
        stims = np.load(f'{MRIFEAT}/{subject}/{subject}_stims.npy')

    feats = []
    tr_idx = np.zeros(len(stims))
    for idx, s in tqdm(enumerate(stims)):
        if s in sharedix:
            tr_idx[idx] = 0
        else:
            tr_idx[idx] = 1
        feat = np.load(f'{featdir}/{s:06}.npy')
        feats.append(feat)
    feats = np.stack(feats)

    os.makedirs(savedir, exist_ok=True)
    feats_tr = feats[tr_idx == 1, :]
    feats_te = feats[tr_idx == 0, :]
    np.save(f'{MRIFEAT}/{subject}/{subject}_stims_tridx.npy', tr_idx)
    np.save(f'{savedir}/{subject}_{use_stim}_{featname}_tr.npy', feats_tr)
    np.save(f'{savedir}/{subject}_{use_stim}_{featname}_te.npy', feats_te)


if __name__ == "__main__":
    main()
