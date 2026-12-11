"""Stage 6 for LAION-fMRI: decoded z, c -> SD v1.4 sampler inputs (init_latent, c) per test image.

Adapted from NSD_dataloader_pipeline/make_sd_inputs.py. Changes: LAION stimulus/test lookup; ROI names
(z from laionEVC, c from laionventral). DDIM sampling (UNet) is not run here.
Output per test image i: {DECODED}/{subj}/sd_inputs/{i:05}_init_latent.npy (1,4,64,64), {i:05}_c.npy (1,77,768),
                         {i:05}_org.png, {i:05}_z.png
"""
import argparse
import os

import numpy as np
import PIL
import torch
from PIL import Image
from diffusers import AutoencoderKL

import laion_common as lc

SD = "CompVis/stable-diffusion-v1-4"


def load_img_from_arr(img_arr):
    image = Image.fromarray(img_arr).convert("RGB").resize((512, 512), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    return 2. * torch.from_numpy(image[None].transpose(0, 3, 1, 2)) - 1.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="sub-01")
    p.add_argument("--roi_z", default="laionEVC")
    p.add_argument("--roi_c", default="laionventral")
    p.add_argument("--seed", type=int, default=42)
    opt = p.parse_args()
    subject = opt.subject
    torch.manual_seed(opt.seed)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    stims_ave = np.load(f'{lc.MRIFEAT}/{subject}/{subject}_stims_ave.npy')
    test_ids = stims_ave[lc.is_test(stims_ave)]  # same order as ridge test rows

    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae").to(device).eval()
    sf = vae.config.scaling_factor
    scores_latent = np.load(f'{lc.DECODED}/{subject}/{subject}_{opt.roi_z}_scores_init_latent.npy')
    scores_c = np.load(f'{lc.DECODED}/{subject}/{subject}_{opt.roi_c}_scores_c.npy')
    assert len(scores_latent) == len(test_ids) == len(scores_c)
    outdir = f'{lc.DECODED}/{subject}/sd_inputs/'
    os.makedirs(outdir, exist_ok=True)

    for imgidx, sid in enumerate(test_ids):
        Image.fromarray(lc.image(sid)).resize((512, 512)).save(f'{outdir}/{imgidx:05}_org.png')
        with torch.no_grad():
            imgarr = torch.Tensor(scores_latent[imgidx].reshape(4, 40, 40)).unsqueeze(0).to(device)
            x = torch.clamp((vae.decode(imgarr / sf).sample + 1.0) / 2.0, 0.0, 1.0)[0]
            im = np.array(Image.fromarray((255. * x.permute(1, 2, 0).cpu().numpy()).astype(np.uint8)).resize((512, 512)))
            Image.fromarray(im).save(f'{outdir}/{imgidx:05}_z.png')
            init_latent = vae.encode(load_img_from_arr(im).to(device)).latent_dist.sample() * sf
        c = scores_c[imgidx].reshape(77, 768)[None].astype(np.float32)
        np.save(f'{outdir}/{imgidx:05}_init_latent.npy', init_latent.cpu().numpy())
        np.save(f'{outdir}/{imgidx:05}_c.npy', c)
    print('init_latent', tuple(init_latent.shape), '| c', c.shape, '|', len(test_ids), 'test images ->', outdir)


if __name__ == "__main__":
    main()
