"""Sana flow matching and RGB sampling conditioned on I-JEPA crop features."""

from collections.abc import Mapping
from math import isfinite

import torch
from diffusers import (
    AutoencoderDC,
    FlowMatchEulerDiscreteScheduler,
    SanaTransformer2DModel,
)
from torch import Tensor, nn
from torch.nn.functional import interpolate, mse_loss

from .models import FEATURE_DIM

SANA_CHECKPOINT = "Efficient-Large-Model/Sana_600M_512px_diffusers"
SANA_REVISION = "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"


class SanaRCDM(nn.Module):
    """Replace Sana's text conditioning with a grid of I-JEPA crop tokens."""

    def __init__(
        self,
        transformer: SanaTransformer2DModel,
        crop_patches: int,
        feature_dim: int = FEATURE_DIM,
    ) -> None:
        super().__init__()
        if crop_patches <= 0 or feature_dim <= 0:
            raise ValueError("crop_patches and feature_dim must be positive.")
        if (
            transformer.config.cross_attention_dim is None
            or transformer.config.guidance_embeds
        ):
            raise ValueError("Use a standard cross-attention Sana flow checkpoint.")

        self.transformer = transformer.requires_grad_(False)
        self.transformer.caption_projection.requires_grad_(True)
        self.transformer.caption_norm.requires_grad_(True)
        for block in self.transformer.transformer_blocks:
            block.attn2.requires_grad_(True)

        self.crop_patches = crop_patches
        self.positions = nn.Parameter(torch.zeros(1, crop_patches**2, feature_dim))
        self.feature_norm = nn.LayerNorm(feature_dim)
        self.feature_proj = nn.Linear(feature_dim, transformer.config.caption_channels)

    def forward(
        self, latents: Tensor, timesteps: Tensor, features: Tensor | None
    ) -> Tensor:
        """Predict flow velocity, with optional row-major crop tokens."""
        mask = None
        if features is None:
            condition = self.feature_proj.weight.new_zeros(
                (latents.size(0), 1, self.feature_proj.out_features)
            )
            # Sana passes 3D masks through to attention as boolean masks.
            mask = condition.new_zeros((latents.size(0), 1, 1), dtype=torch.bool)
        else:
            if features.shape != (latents.size(0), *self.positions.shape[1:]):
                raise ValueError(
                    f"features must have shape (batch, {self.crop_patches**2}, "
                    f"{self.feature_proj.in_features})."
                )
            features = features.to(dtype=self.feature_proj.weight.dtype)
            condition = self.feature_proj(self.feature_norm(features) + self.positions)
        return self.transformer(
            hidden_states=latents,
            timestep=timesteps,
            encoder_hidden_states=condition,
            encoder_attention_mask=mask,
            return_dict=False,
        )[0]

    def trainable_state_dict(self) -> dict[str, Tensor]:
        """Return only the parameters updated during fine-tuning."""
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }

    def load_trainable_state_dict(self, state: Mapping[str, Tensor]) -> None:
        """Restore the conditioning weights on top of the same base checkpoint."""
        expected = {
            name
            for name, parameter in self.named_parameters()
            if parameter.requires_grad
        }
        if state.keys() != expected:
            raise ValueError(
                "Checkpoint parameters do not match the Sana conditioning layers."
            )
        self.load_state_dict(state, strict=False)


def load_sana_rcdm(
    checkpoint: str = SANA_CHECKPOINT,
    *,
    crop_patches: int = 7,
    revision: str | None = None,
) -> tuple[SanaRCDM, AutoencoderDC, FlowMatchEulerDiscreteScheduler]:
    """Load the pretrained transformer, frozen DC-AE, and matching flow schedule."""
    if checkpoint == SANA_CHECKPOINT and revision is None:
        revision = SANA_REVISION
    transformer = SanaTransformer2DModel.from_pretrained(
        checkpoint, subfolder="transformer", revision=revision
    )
    vae = AutoencoderDC.from_pretrained(checkpoint, subfolder="vae", revision=revision)
    schedule = FlowMatchEulerDiscreteScheduler.load_config(
        checkpoint, subfolder="scheduler", revision=revision
    )
    # The 512px checkpoint stores its flow shift under the DPM solver's config key.
    scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=schedule["num_train_timesteps"],
        shift=schedule.get("flow_shift", schedule.get("shift", 1.0)),
    )
    return (
        SanaRCDM(transformer, crop_patches),
        vae.requires_grad_(False).eval(),
        scheduler,
    )


@torch.no_grad()
def encode_sana_crops(model: SanaRCDM, vae: AutoencoderDC, pixels: Tensor) -> Tensor:
    """Resize uint8 target crops to Sana's native size and encode scaled latents."""
    side = model.transformer.config.sample_size * vae.spatial_compression_ratio
    images = interpolate(
        pixels.float(),
        size=(side, side),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    images = images.div_(127.5).sub_(1).to(dtype=vae.dtype)
    return vae.encode(images).latent * vae.config.scaling_factor


def flow_matching_loss(
    model: SanaRCDM,
    scheduler: FlowMatchEulerDiscreteScheduler,
    latents: Tensor,
    features: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Train Sana to predict noise minus clean latent on its shifted schedule."""
    indices = torch.randint(
        len(scheduler.timesteps),
        (len(latents),),
        device=latents.device,
        generator=generator,
    )
    timesteps = scheduler.timesteps.to(latents.device)[indices]
    sigmas = scheduler.sigmas.to(latents.device)[indices].view(-1, 1, 1, 1)
    noise = torch.randn(
        latents.shape, device=latents.device, dtype=latents.dtype, generator=generator
    )
    noisy = torch.lerp(latents, noise, sigmas.to(latents.dtype))
    prediction = model(noisy, timesteps, features)
    return mse_loss(prediction.float(), noise.float() - latents.float())


@torch.inference_mode()
def sample_sana_rgb(
    model: SanaRCDM,
    vae: AutoencoderDC,
    scheduler: FlowMatchEulerDiscreteScheduler,
    features: Tensor,
    *,
    steps: int = 25,
    condition_scale: float = 1.0,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Sample RGB crops in [0, 1] with classifier-free guidance on flow velocity."""
    if steps <= 0:
        raise ValueError("steps must be positive.")
    if not isfinite(condition_scale) or condition_scale < 0:
        raise ValueError("condition_scale must be finite and nonnegative.")
    model.eval()
    scheduler = FlowMatchEulerDiscreteScheduler.from_config(scheduler.config)
    scheduler.set_timesteps(steps, device=features.device)
    side = model.transformer.config.sample_size
    latents = torch.randn(
        (len(features), vae.config.latent_channels, side, side),
        device=features.device,
        dtype=model.transformer.dtype,
        generator=generator,
    )
    conditioning = None if condition_scale == 0.0 else features
    for step in scheduler.timesteps:
        timestep = step.expand(len(features))
        velocity = model(latents, timestep, conditioning)
        if condition_scale not in (0.0, 1.0):
            unconditioned = model(latents, timestep, None)
            velocity = unconditioned + condition_scale * (velocity - unconditioned)
        latents = scheduler.step(velocity, step, latents).prev_sample
    pixels = vae.decode(latents.to(dtype=vae.dtype) / vae.config.scaling_factor).sample
    return (pixels.float() / 2 + 0.5).clamp_(0, 1)
