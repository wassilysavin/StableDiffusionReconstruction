"""Stage 6: decoded z, c -> SD v1.4 sampler inputs (init_latent, c) per test image.

Input-building half of codes/diffusion_sd1/diffusion_decoding.py (method 'cvpr'), ported to diffusers.
Changes marked # CHANGED. DDIM sampling (UNet) is not run here.
Output per test image i: {DECODED}/{subj}/sd_inputs/{i:05}_init_latent.npy (1,4,64,64), {i:05}_c.npy (1,77,768),
                         {i:05}_org.png (stimulus), {i:05}_z.png (image decoded from predicted z)
"""
import argparse
import os

import h5py
import numpy as np
import PIL
import scipy.io
import torch
from PIL import Image
from diffusers import AutoencoderKL

from paths import NSD, MRIFEAT, DECODED, EXPDESIGN  # CHANGED

SD = "CompVis/stable-diffusion-v1-4"


def load_img_from_arr(img_arr):
    image = Image.fromarray(img_arr).convert("RGB")
    w, h = 512, 512
    image = image.resize((w, h), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2. * image - 1.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", required=True, type=str)
    parser.add_argument("--seed", type=int, default=42)
    opt = parser.parse_args()
    subject = opt.subject
    torch.manual_seed(opt.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    sharedix = scipy.io.loadmat(EXPDESIGN)['sharedix'] - 1
    sdataset = h5py.File(f'{NSD}/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5', 'r')['imgBrick']
    stims_ave = np.load(f'{MRIFEAT}/{subject}/{subject}_stims_ave.npy')
    tr_idx = np.array([0 if s in sharedix else 1 for s in stims_ave])

    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae").to(device).eval()
    sf = vae.config.scaling_factor  # 0.18215

    scores_latent = np.load(f'{DECODED}/{subject}/{subject}_early_scores_init_latent.npy')
    scores_c = np.load(f'{DECODED}/{subject}/{subject}_ventral_scores_c.npy')
    outdir = f'{DECODED}/{subject}/sd_inputs/'  # CHANGED
    os.makedirs(outdir, exist_ok=True)

    for imgidx in range(len(scores_latent)):  # CHANGED: loop over all test images (original: one --imgidx)
        imgidx_te = np.where(tr_idx == 0)[0][imgidx]
        idx73k = stims_ave[imgidx_te]
        Image.fromarray(np.squeeze(sdataset[idx73k]).astype(np.uint8)).save(f'{outdir}/{imgidx:05}_org.png')

        with torch.no_grad():
            # z (Image): predicted latent -> decode -> 512px -> encode = init_latent
            imgarr = torch.Tensor(scores_latent[imgidx, :].reshape(4, 40, 40)).unsqueeze(0).to(device)
            x = vae.decode(imgarr / sf).sample  # == model.decode_first_stage
            x = torch.clamp((x + 1.0) / 2.0, min=0.0, max=1.0)[0]
            x = (255. * x.permute(1, 2, 0).cpu().numpy()).astype(np.uint8)
            im = np.array(Image.fromarray(x).resize((512, 512)))
            Image.fromarray(im).save(f'{outdir}/{imgidx:05}_z.png')

            init_image = load_img_from_arr(im).to(device)
            init_latent = vae.encode(init_image).latent_dist.sample() * sf  # == get_first_stage_encoding

        # c (Semantics)
        c = scores_c[imgidx, :].reshape(77, 768)[None].astype(np.float32)

        np.save(f'{outdir}/{imgidx:05}_init_latent.npy', init_latent.cpu().numpy())
        np.save(f'{outdir}/{imgidx:05}_c.npy', c)
    print('init_latent', tuple(init_latent.shape), '| c', c.shape, '|', len(scores_latent), 'test images ->', outdir)


if __name__ == "__main__":
    main()
