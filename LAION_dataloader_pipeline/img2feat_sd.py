"""Stage 4a for LAION-fMRI: image -> z (init_latent), human captions -> c, one .npy per image id.

Adapted from NSD_dataloader_pipeline/img2feat_sd.py (diffusers SD v1.4: VAE + CLIP ViT-L/14 text encoder).
NSD -> LAION changes: image from task-images_stimuli.h5 (1000px JPEG) instead of imgBrick (425px);
captions from task-images_desc-captions.csv (human only) instead of COCO.
Output: {FEAT}/init_latent/{id:06}.npy (6400,), {FEAT}/c/{id:06}.npy (59136,)
"""
import argparse
import os

import numpy as np
import PIL
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer

import laion_common as lc

SD = "CompVis/stable-diffusion-v1-4"


def load_img_from_arr(img_arr, resolution):
    image = Image.fromarray(img_arr).convert("RGB")
    image = image.resize((resolution, resolution), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = torch.from_numpy(image[None].transpose(0, 3, 1, 2))
    return 2. * image - 1.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", default="sub-01", help="process this subject's images (stims_ave.npy)")
    p.add_argument("--seed", type=int, default=42)
    opt = p.parse_args()
    torch.manual_seed(opt.seed)
    resolution = 320
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    ids = np.load(f'{lc.MRIFEAT}/{opt.subject}/{opt.subject}_stims_ave.npy')
    os.makedirs(f'{lc.FEAT}/init_latent/', exist_ok=True)
    os.makedirs(f'{lc.FEAT}/c/', exist_ok=True)

    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae").to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(SD, subfolder="text_encoder").to(device).eval()

    for s in tqdm(ids):
        if os.path.exists(f'{lc.FEAT}/c/{s:06}.npy'):
            continue
        with torch.no_grad():
            init_image = load_img_from_arr(lc.image(s), resolution).to(device)
            init_latent = vae.encode(init_image).latent_dist.sample() * vae.config.scaling_factor  # (1,4,40,40)
            tok = tokenizer(lc.captions(s), truncation=True, max_length=77, padding="max_length", return_tensors="pt")
            c = text_encoder(tok.input_ids.to(device)).last_hidden_state.mean(axis=0).unsqueeze(0)  # (1,77,768)
        np.save(f'{lc.FEAT}/init_latent/{s:06}.npy', init_latent.cpu().numpy().flatten())
        np.save(f'{lc.FEAT}/c/{s:06}.npy', c.cpu().numpy().flatten())


if __name__ == "__main__":
    main()
