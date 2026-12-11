"""Stage 5: ridge regression X (voxels) -> Y (init_latent or c), predict test images.

Copy of NSD_dataloader_pipeline/ridge.py; only the paths import differs (LAION outputs).
Train: single trials (betas_tr, each_*_tr). Test: averaged images (betas_ave_te, ave_*_te).
Output: {DECODED}/{subj}/{subj}_{roi}_scores_{target}.npy  (n_test_images, target dims)
"""
import argparse
import os

import numpy as np
from himalaya.backend import set_backend
from himalaya.ridge import RidgeCV
from himalaya.scoring import correlation_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from laion_common import MRIFEAT, DECODED, FEAT as NSDFEAT  # LAION paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, default='', help="init_latent or c")
    parser.add_argument("--roi", required=True, type=str, nargs="*", help="early / ventral / ...")
    parser.add_argument("--subject", type=str, default=None, help="subj01 / subj02 / subj05 / subj07")
    opt = parser.parse_args()
    target = opt.target
    roi = opt.roi
    subject = opt.subject

    backend = set_backend("numpy", on_error="warn")

    if target == 'c' or target == 'init_latent':  # CVPR
        alpha = [0.000001, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1]
    else:  # text / GAN / depth decoding
        alpha = [10000, 20000, 40000]

    ridge = RidgeCV(alphas=alpha)
    preprocess_pipeline = make_pipeline(StandardScaler(with_mean=True, with_std=True))
    pipeline = make_pipeline(preprocess_pipeline, ridge)

    mridir = f'{MRIFEAT}/{subject}/'
    featdir = f'{NSDFEAT}/subjfeat/'
    savedir = f'{DECODED}/{subject}/'
    os.makedirs(savedir, exist_ok=True)

    X = []
    X_te = []
    for croi in roi:
        if 'conv' in target:  # GAN features use averaged train data
            cX = np.load(f'{mridir}/{subject}_{croi}_betas_ave_tr.npy').astype("float32")
        else:
            cX = np.load(f'{mridir}/{subject}_{croi}_betas_tr.npy').astype("float32")
        cX_te = np.load(f'{mridir}/{subject}_{croi}_betas_ave_te.npy').astype("float32")
        X.append(cX)
        X_te.append(cX_te)
    X = np.hstack(X)
    X_te = np.hstack(X_te)

    Y = np.load(f'{featdir}/{subject}_each_{target}_tr.npy').astype("float32").reshape([X.shape[0], -1])
    Y_te = np.load(f'{featdir}/{subject}_ave_{target}_te.npy').astype("float32").reshape([X_te.shape[0], -1])

    print(f'Now making decoding model for... {subject}:  {roi}, {target}')
    print(f'X {X.shape}, Y {Y.shape}, X_te {X_te.shape}, Y_te {Y_te.shape}')
    pipeline.fit(X, Y)
    scores = pipeline.predict(X_te)
    rs = correlation_score(Y_te.T, scores.T)
    print(f'Prediction accuracy is: {np.mean(rs):3.3}')

    np.save(f'{savedir}/{subject}_{"_".join(roi)}_scores_{target}.npy', scores)


if __name__ == "__main__":
    main()
