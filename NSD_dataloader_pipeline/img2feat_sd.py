"""Stage 4a: image -> z (init_latent), captions -> c, one .npy per 73k image id.

Port of codes/utils/img2feat_sd.py to diffusers (same SD v1.4 weights: VAE + CLIP ViT-L/14 text encoder).
Changes marked # CHANGED.
- runs on cuda / mps / cpu
- only VAE + text encoder are loaded; the original's img2img sampling result was never saved, so it is skipped
- captions read once from the COCO jsons (original re-opened COCO per image)
- --subject: process only that subject's images (stims_ave.npy) instead of an --imgidx range
Output: {NSDFEAT}/init_latent/{id:06}.npy (6400,), {NSDFEAT}/c/{id:06}.npy (59136,)
"""
import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
import PIL
import torch
from PIL import Image
from tqdm import tqdm
from diffusers import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer

from paths import NSD, NSDFEAT, MRIFEAT  # CHANGED

SD = "CompVis/stable-diffusion-v1-4"  # CHANGED: HF diffusers weights == sd-v1-4.ckpt


def load_img_from_arr(img_arr, resolution):
    image = Image.fromarray(img_arr).convert("RGB")
    w, h = resolution, resolution
    image = image.resize((w, h), resample=PIL.Image.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2. * image - 1.


def load_captions():  # CHANGED: cocoId -> list of captions, built once
    info = pd.read_csv(f'{NSD}/nsddata/experiments/nsd/nsd_stim_info_merged.csv', index_col=0)
    caps = {}
    for split in ['train2017', 'val2017']:
        with open(f'{NSD}/nsddata_stimuli/stimuli/nsd/annotations/captions_{split}.json') as f:
            for a in json.load(f)['annotations']:
                caps.setdefault(a['image_id'], []).append(a['caption'])
    return lambda s: caps[info.loc[s, 'cocoId']]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgidx", nargs="*", type=int, help="start and end 73k ids")
    parser.add_argument("--subject", type=str, default=None, help="CHANGED: only this subject's images")
    parser.add_argument("--seed", type=int, default=42)
    opt = parser.parse_args()

    torch.manual_seed(opt.seed)  # CHANGED: was pytorch_lightning.seed_everything
    resolution = 320
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

    if opt.subject:
        ids = np.load(f'{MRIFEAT}/{opt.subject}/{opt.subject}_stims_ave.npy')
    else:
        ids = range(opt.imgidx[0], opt.imgidx[1])

    os.makedirs(f'{NSDFEAT}/init_latent/', exist_ok=True)
    os.makedirs(f'{NSDFEAT}/c/', exist_ok=True)

    vae = AutoencoderKL.from_pretrained(SD, subfolder="vae").to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(SD, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(SD, subfolder="text_encoder").to(device).eval()
    captions = load_captions()
    imgs = h5py.File(f'{NSD}/nsddata_stimuli/stimuli/nsd/nsd_stimuli.hdf5', 'r')['imgBrick']

    for s in tqdm(ids):
        with torch.no_grad():
            # z: == model.get_first_stage_encoding(model.encode_first_stage(x)): posterior sample * 0.18215
            init_image = load_img_from_arr(imgs[s], resolution).to(device)
            init_latent = vae.encode(init_image).latent_dist.sample() * vae.config.scaling_factor  # (1,4,40,40)

            # c: == FrozenCLIPEmbedder on all captions, mean over captions
            prompt = captions(s)
            tok = tokenizer(prompt, truncation=True, max_length=77, padding="max_length", return_tensors="pt")
            c = text_encoder(tok.input_ids.to(device)).last_hidden_state.mean(axis=0).unsqueeze(0)  # (1,77,768)

        np.save(f'{NSDFEAT}/init_latent/{s:06}.npy', init_latent.cpu().numpy().flatten())
        np.save(f'{NSDFEAT}/c/{s:06}.npy', c.cpu().numpy().flatten())


if __name__ == "__main__":
    main()
