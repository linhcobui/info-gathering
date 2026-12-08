"""Frozen SD3 VAE latents for the flow-matching world model (submodules/adaptive_wm/IsaacLab_wm).

The VAE wrapper is the submodule's own `vae.ImageVAE`, so the latent convention matches its world model exactly:
    z = (posterior.mode() - shift_factor) * scaling_factor        (SD3: shift 0.0609, scale 1.5305)
computed in FP32 and stored as FP16. A 64 px frame becomes a 16 x 8 x 8 latent (8x spatial downsampling).

Frames go in at 64 px as they are stored (drawercube) or as the shared 224 -> 64 px PIL BOX cache that Dreamer reads
(shell game, info_gathering.dataset_shellgame.resolve_store). No further resize happens here, unlike
ImageVAE.encode, which resizes bilinearly.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ADAPTIVE_WM = Path(__file__).resolve().parents[3] / "submodules" / "adaptive_wm" / "IsaacLab_wm"
DEFAULT_VAE = "stabilityai/stable-diffusion-3-medium-diffusers"
LATENT_CHANNELS = 16
DOWNSAMPLE = 8


def import_adaptive_wm():
    """Put the IsaacLab_wm folder on sys.path (it is a flat folder of modules, not a package)."""
    if not ADAPTIVE_WM.exists():
        raise FileNotFoundError(f"{ADAPTIVE_WM} missing: git submodule update --init submodules/adaptive_wm, "
                                "then git -C submodules/adaptive_wm sparse-checkout set IsaacLab_wm")
    if str(ADAPTIVE_WM) not in sys.path:
        sys.path.insert(0, str(ADAPTIVE_WM))


def load_vae(model_id=DEFAULT_VAE, device="cuda:0", revision=None):
    """The submodule's frozen FP32 SD3 VAE (gated on Hugging Face: accept the licence, then `hf auth login`)."""
    import_adaptive_wm()
    from vae import ImageVAE
    return ImageVAE(model_id, device=device, revision=revision)


def hub_revision(model_id, revision=None):
    """The commit hash the Hub resolves `model_id` to (None for a local folder or when offline)."""
    if Path(model_id).exists():
        return None
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id, revision=revision).sha
    except Exception:
        return None


def to_unit_range(rgb_uint8, device):
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32 in [-1, 1], the VAE's input range."""
    x = torch.as_tensor(np.ascontiguousarray(rgb_uint8), device=device).permute(0, 3, 1, 2).float()
    return x / 127.5 - 1.0


@torch.no_grad()
def encode_frames(vae, rgb_uint8):
    """(N, H, W, 3) uint8 at the store's size -> (N, 16, H/8, W/8) float32 scaled latents."""
    return vae._posterior_mode(to_unit_range(rgb_uint8, vae.device))


@torch.no_grad()
def decode_latents(vae, z):
    """(N, 16, h, w) scaled latents -> (N, H, W, 3) uint8."""
    rgb = vae.decode(torch.as_tensor(z)).permute(0, 2, 3, 1)
    return (rgb * 255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
