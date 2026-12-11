"""Pixel reconstruction training from frozen I-JEPA features."""

import torch
from ijepa.data import ImageNetNormalize
from ijepa.model import ViTEncoder, ViTPredictor
from torch import Tensor
from torch.nn.functional import l1_loss
from torch.optim import Optimizer

from .models import RGBDecoder


@torch.no_grad()
def encode_rgb_crops(
    encoder: ViTEncoder,
    normalize: ImageNetNormalize,
    images: Tensor,
    *,
    crop_patches: int,
    generator: torch.Generator | None = None,
    predictor: ViTPredictor | None = None,
) -> tuple[Tensor, Tensor]:
    """Pair one square crop of I-JEPA features with its RGB pixels per image.

    Without a predictor, select features from full-image encodings. With a
    predictor, encode only visible patches and predict the hidden crop tokens.
    The optional CPU generator controls the sampled patch coordinates.
    """
    if (
        images.ndim != 4
        or images.size(0) == 0
        or images.size(1) != 3
        or images.dtype != torch.uint8
    ):
        raise ValueError("images must be a nonempty uint8 batch of RGB images.")

    patch_size = encoder.patch_embed.kernel_size[0]
    grid_size = encoder.image_size // patch_size
    if not 1 <= crop_patches <= grid_size:
        raise ValueError(f"crop_patches must be between 1 and {grid_size}.")

    encoder.eval()
    normalized = normalize(images)
    if crop_patches == grid_size:
        if predictor is not None:
            raise ValueError("Predicting a crop requires context patches outside it.")
        return encoder(normalized), images

    positions = torch.randint(
        grid_size - crop_patches + 1,
        (len(images), 2),
        generator=generator,
        device="cpu",
    ).tolist()
    patch_grid = torch.arange(grid_size**2, device=images.device).view(
        grid_size, grid_size
    )
    crop_indices = []
    pixel_crops = []
    for image, (top, left) in zip(images, positions, strict=True):
        bottom, right = top + crop_patches, left + crop_patches
        crop_indices.append(patch_grid[top:bottom, left:right].flatten())
        pixel_crops.append(
            image[
                :,
                top * patch_size : bottom * patch_size,
                left * patch_size : right * patch_size,
            ]
        )
    targets = torch.stack(crop_indices)
    if predictor is None:
        encoded = encoder(normalized)
        features = encoded.gather(
            1, targets[..., None].expand(-1, -1, encoded.size(-1))
        )
    else:
        patch_indices = patch_grid.flatten().expand(len(images), -1)
        visible = torch.ones_like(patch_indices, dtype=torch.bool).scatter_(
            1, targets, False
        )
        context_indices = patch_indices[visible].view(len(images), -1)
        context = encoder(normalized, patch_indices=context_indices)
        features = predictor.eval()(context, context_indices, targets)
    return features, torch.stack(pixel_crops)


def reconstruction_loss(
    encoder: ViTEncoder,
    decoder: RGBDecoder,
    normalize: ImageNetNormalize,
    images: Tensor,
    *,
    training: bool = True,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Compute mean absolute RGB error for the decoder's patch grid size.

    Place both models, the normalizer, and the (B, 3, H, W) images on the same
    device. Only the decoder participates in backpropagation.
    """
    if decoder.patch_size != encoder.patch_embed.kernel_size[0]:
        raise ValueError("The decoder and encoder must use the same patch size.")
    features, targets = encode_rgb_crops(
        encoder, normalize, images, crop_patches=decoder.grid_size, generator=generator
    )
    decoder.train(training)
    predictions = decoder(features)
    if predictions.shape != targets.shape:
        raise ValueError("The decoder output must have the same shape as the crops.")
    loss = l1_loss(predictions.float(), targets.float() / 255)
    if not torch.isfinite(loss):
        raise FloatingPointError("RGB reconstruction loss must be finite.")
    return loss


def train_step(
    encoder: ViTEncoder,
    decoder: RGBDecoder,
    normalize: ImageNetNormalize,
    optimizer: Optimizer,
    images: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Update the decoder on one batch and return the detached RGB loss."""
    loss = reconstruction_loss(encoder, decoder, normalize, images, generator=generator)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach()
