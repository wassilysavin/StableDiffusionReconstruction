from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torch import nn


# v1-inference.yaml defines the architecture. sd-v1-4.ckpt supplies the VAE and U-Net weights.
# See codes/diffusion_sd1/diffusion_decoding.py:115–120 for the original SD 1.4 setup.
AUTHOR_LDM_PATH = Path("codes/diffusion_sd1/stable-diffusion")
AUTHOR_CONFIG_PATH = Path("configs/stable-diffusion/v1-inference.yaml")


# Stand in for Lightning's ModelCheckpoint so PyTorch can read legacy metadata.
class CheckpointMetadata:
    pass


# Memory-map sd-v1-4.ckpt on CPU to avoid copying all weights up front.
def load_checkpoint(checkpoint):
    numpy_core = np._core if hasattr(np, "_core") else np.core
    permitted_metadata = [
        (numpy_core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype,
        np.dtypes.Float64DType,
        np.dtypes.Float32DType,
        (CheckpointMetadata, "pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint"),
    ]
    with torch.serialization.safe_globals(permitted_metadata):
        payload = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    return payload["state_dict"]


# Load the authors' LDM code and YAML so the layers match the SD 1.4 weights.
def load_author_config(author_repo):
    from omegaconf import OmegaConf

    ldm = Path(author_repo).resolve() / AUTHOR_LDM_PATH
    config = OmegaConf.load(ldm / AUTHOR_CONFIG_PATH)
    sys.dont_write_bytecode = True
    if str(ldm) not in sys.path:
        sys.path.insert(0, str(ldm))
    return OmegaConf.to_container(config.model.params, resolve=True)


# Strip the checkpoint prefix to match each component's own parameter names.
def load_component(module, state, prefix):
    weights = {name[len(prefix):]: tensor for name, tensor in state.items() if name.startswith(prefix)}
    module.load_state_dict(weights, strict=True, assign=True)


# Use the frozen SD autoencoder to move between RGB images and diffusion latents.
class StableDiffusionVAE(nn.Module):

    # Build the VAE from first_stage_config to match the first_stage_model weights.
    def __init__(self, config, state):
        super().__init__()
        from ldm.modules.diffusionmodules.model import Decoder, Encoder
        from ldm.modules.distributions.distributions import DiagonalGaussianDistribution

        model = config["first_stage_config"]["params"]
        ddconfig = model["ddconfig"]
        embed_dim, z_channels = model["embed_dim"], ddconfig["z_channels"]
        if not ddconfig["double_z"]:
            raise ValueError("The VAE configuration must use a Gaussian posterior")
        with torch.device("meta"):
            self.encoder = Encoder(**ddconfig)
            self.decoder = Decoder(**ddconfig)
            self.quant_conv = nn.Conv2d(2 * z_channels, 2 * embed_dim, 1)
            self.post_quant_conv = nn.Conv2d(embed_dim, z_channels, 1)
        self.distribution = DiagonalGaussianDistribution
        self.scale_factor = config["scale_factor"]
        load_component(self, state, "first_stage_model.")
        self.eval().requires_grad_(False)

    # Sample a latent from the resized draft and scale it for diffusion.
    def encode(self, image):
        posterior = self.distribution(self.quant_conv(self.encoder(image)))
        return posterior.sample() * self.scale_factor

    # Undo the SD latent scale before the VAE maps a latent back to RGB.
    def decode(self, latent):
        return self.decoder(self.post_quant_conv((1.0 / self.scale_factor) * latent))


# Normalize the 512×512 RGB draft to [-1, 1] for the VAE encoder.
def image_tensor(image):
    image = image.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS)
    rgb = np.asarray(image).astype(np.float32) / 255.0
    return torch.from_numpy((2.0 * rgb - 1.0).transpose(2, 0, 1)[None])


# Convert the VAE's [-1, 1] output to 8-bit RGB for resizing or PNG export.
def decoded_image(decoded):
    rgb = ((decoded[0] + 1.0) / 2.0).clamp(0, 1).cpu().numpy()
    return Image.fromarray((255.0 * rgb.transpose(1, 2, 0)).astype(np.uint8))


# Use --device or PyTorch's MPS availability to choose where to run SD.
def select_device(requested):
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable in this process. Use --device cpu or run with MPS access.")
    return torch.device(requested)


# Expose the frozen SD U-Net and noise schedule to the authors' DDIM sampler.
class NoisePredictor(nn.Module):

    # Load the U-Net and schedule from the same checkpoint to keep timesteps consistent.
    def __init__(self, config, state):
        super().__init__()
        from ldm.modules.diffusionmodules.openaimodel import UNetModel

        with torch.device("meta"):
            self.unet = UNetModel(**config["unet_config"]["params"])
        load_component(self.unet, state, "model.diffusion_model.")
        for name in ("betas", "alphas_cumprod", "alphas_cumprod_prev"):
            self.register_buffer(name, state[name])
        self.num_timesteps = config["timesteps"]
        self.eval().requires_grad_(False)

    # Use the schedule buffer's device so DDIM creates tensors alongside the U-Net.
    @property
    def device(self):
        return self.betas.device

    # Use the noisy latent, timestep and text embedding to predict noise for DDIM.
    def apply_model(self, image, step, conditioning):
        return self.unet(image, timesteps=step, context=conditioning)


# Adapt the bundled DDIM sampler for CPU and MPS (ldm/models/diffusion/ddim.py:19–23).
def make_sampler(model):
    from ldm.models.diffusion.ddim import DDIMSampler

    # Override CUDA placement so DDIM can use the model's actual device.
    class DeviceSampler(DDIMSampler):
        # Keep the schedule on the model device and cast float64 to float32 for MPS.
        def register_buffer(self, name, value):
            if isinstance(value, torch.Tensor):
                if self.model.device.type == "mps" and value.dtype == torch.float64:
                    value = value.float()
                value = value.to(self.model.device)
            setattr(self, name, value)

    return DeviceSampler(model)


# Use predicted z for the draft and predicted c to guide the final image (§3.3).
def reconstruct(vae, sampler, z, c, unconditional, steps=50, strength=0.8):
    # Resize the 320×320 draft to 512×512 and re-encode it (§3.3, i–ii).
    # See codes/diffusion_sd1/diffusion_decoding.py:155–179.
    coarse = decoded_image(vae.decode(z))
    initial = vae.encode(image_tensor(coarse.resize((512, 512))).to(z.device))
    sampler.make_schedule(ddim_num_steps=steps, ddim_eta=0.0, verbose=False)
    start = int(strength * steps)
    timestep = torch.tensor([start], dtype=torch.long, device=z.device)
    # Guide denoising with predicted c (§3.3, iii, codes/diffusion_sd1/diffusion_decoding.py:196–205).
    noisy = sampler.stochastic_encode(initial, timestep)
    final = sampler.decode(
        noisy, c, start, unconditional_guidance_scale=5.0,
        unconditional_conditioning=unconditional,
    )
    return decoded_image(vae.decode(final))


# Encode empty text with the local CLIP model to get the unconditional DDIM input.
@torch.inference_mode()
def empty_prompt(sd_dir, device):
    from transformers import CLIPTextModel, CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(sd_dir / "tokenizer", local_files_only=True)
    encoder = CLIPTextModel.from_pretrained(sd_dir / "text_encoder", local_files_only=True).eval().to(device)
    # See codes/diffusion_sd1/diffusion_decoding.py:196–203.
    ids = tokenizer([""], max_length=77, padding="max_length", return_tensors="pt").input_ids
    return encoder(ids.to(device)).last_hidden_state.cpu().numpy()


# Combine the saved SD weights and predicted z and c to render one seeded image.
@torch.inference_mode()
def generate(repo, checkpoint, device, values, seed, steps, strength):
    config = load_author_config(repo)
    state = load_checkpoint(checkpoint)
    vae = StableDiffusionVAE(config, state).to(device)
    model = NoisePredictor(config, state).to(device)
    del state
    data = {k: torch.from_numpy(values[k]).to(device) for k in ("z", "c", "unconditional")}
    torch.manual_seed(seed)
    return reconstruct(vae, make_sampler(model), **data, steps=steps, strength=strength)
