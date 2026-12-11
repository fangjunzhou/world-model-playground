"""I-JEPA target features and their RGB Transformer decoder."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

import torch
from ijepa.model import ViTEncoder, ViTPredictor, _patch_positions, _vit_blocks
from torch import Tensor, nn

IMAGE_SIZE = 224
PATCH_SIZE = 14
FEATURE_DIM = 1280
ENCODER_CHECKPOINT = "IN1K-vit.h.14-300e.pth.tar"


class RGBDecoder(nn.Module):
    """Decode a square grid of I-JEPA patch features with a Transformer.

    :param image_size: Height and width of the reconstructed image.
    :param patch_size: Height and width of each non-overlapping output patch.
    :param embed_dim: Width of the incoming I-JEPA features.
    :param decoder_embed_dim: Transformer width, a positive multiple of four.
    :param depth: Number of transformer blocks.
    :param num_heads: Number of attention heads, a divisor of the transformer width.
    """

    pos_embed: Tensor

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        patch_size: int = PATCH_SIZE,
        embed_dim: int = FEATURE_DIM,
        decoder_embed_dim: int = 768,
        depth: int = 8,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be a positive multiple of patch_size.")
        if embed_dim <= 0 or depth <= 0:
            raise ValueError("embed_dim and depth must be positive.")
        if decoder_embed_dim <= 0 or decoder_embed_dim % 4:
            raise ValueError("decoder_embed_dim must be a positive multiple of four.")
        if num_heads <= 0 or decoder_embed_dim % num_heads:
            raise ValueError(
                "num_heads must be a positive divisor of decoder_embed_dim."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.num_patches = self.grid_size**2
        self.input_proj = nn.Linear(embed_dim, decoder_embed_dim)
        self.register_buffer(
            "pos_embed",
            _patch_positions(self.grid_size, decoder_embed_dim),
            persistent=False,
        )
        self.blocks = _vit_blocks(decoder_embed_dim, depth, num_heads)
        self.norm = nn.LayerNorm(decoder_embed_dim, eps=1e-6)
        self.output_proj = nn.Linear(decoder_embed_dim, patch_size**2 * 3)

    @property
    def config(self) -> dict[str, int]:
        """Return the constructor settings needed to reload the decoder."""
        return {
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "embed_dim": self.input_proj.in_features,
            "decoder_embed_dim": self.input_proj.out_features,
            "depth": len(self.blocks),
            "num_heads": self.blocks[0].self_attn.num_heads,
        }

    @classmethod
    def from_checkpoint(cls, checkpoint: Mapping[str, Any]) -> Self:
        """Restore a training checkpoint, including the original small decoder."""
        # The original training code saved the crop geometry but omitted the Transformer size.
        config = {"decoder_embed_dim": 384, "depth": 4, "num_heads": 8}
        config.update(checkpoint.get("decoder_config", {}))
        decoder = cls(**config)
        decoder.load_state_dict(checkpoint["decoder"])
        return decoder

    def forward(self, features: Tensor) -> Tensor:
        """Reconstruct RGB images from row-major features of shape (B, N, D).

        Returns a tensor of shape (B, 3, image_size, image_size) in [0, 1].
        """
        embed_dim = self.input_proj.in_features
        if features.ndim != 3 or features.shape[1:] != (self.num_patches, embed_dim):
            raise ValueError(
                f"features must have shape (batch, {self.num_patches}, {embed_dim})."
            )

        tokens = self.input_proj(features)
        tokens = tokens + self.pos_embed.to(dtype=tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        patches = self.output_proj(self.norm(tokens)).sigmoid()

        grid, patch = self.grid_size, self.patch_size
        pixels = patches.reshape(features.size(0), grid, grid, patch, patch, 3)
        pixels = pixels.permute(0, 5, 1, 3, 2, 4)
        return pixels.reshape(features.size(0), 3, self.image_size, self.image_size)


def _load_ijepa_checkpoint(checkpoint_path: Path, download: bool) -> dict[str, Any]:
    if download and not checkpoint_path.is_file():
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(
            f"https://dl.fbaipublicfiles.com/ijepa/{ENCODER_CHECKPOINT}",
            checkpoint_path,
        )
    return torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True)


def _make_ijepa_encoder() -> ViTEncoder:
    with torch.device("meta"):
        return ViTEncoder(
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            embed_dim=FEATURE_DIM,
            depth=32,
            num_heads=16,
        )


def _load_ijepa_weights(
    model: ViTEncoder | ViTPredictor,
    state: Mapping[str, Tensor],
    position_key: str,
    device: torch.device,
) -> None:
    state = {key.removeprefix("module."): value for key, value in state.items()}
    positions = state.pop(position_key).squeeze(0)
    if positions.shape != model.pos_embed.shape:
        raise ValueError(f"Unexpected {position_key} shape: {positions.shape}")
    model.pos_embed = positions

    names = {
        "patch_embed.proj.": "patch_embed.",
        "predictor_embed.": "input_proj.",
        "predictor_blocks.": "blocks.",
        "predictor_norm.": "norm.",
        "predictor_proj.": "output_proj.",
        ".attn.qkv.": ".self_attn.in_proj_",
        ".attn.proj.": ".self_attn.out_proj.",
        ".mlp.fc1.": ".linear1.",
        ".mlp.fc2.": ".linear2.",
    }
    weights = {}
    for key, value in state.items():
        for original, local in names.items():
            key = key.replace(original, local)
        weights[key] = value.squeeze(0).squeeze(0) if key == "mask_token" else value
    model.load_state_dict(weights, assign=True)
    model.to(device).requires_grad_(False).eval()


def load_ijepa_target_encoder(
    checkpoint_path: Path, device: torch.device, *, download: bool = False
) -> ViTEncoder:
    """Load the frozen ViT-H/14 target encoder from Meta's ImageNet-1K checkpoint.

    Set ``download`` to fetch the official checkpoint if the path is missing.
    """
    encoder = _make_ijepa_encoder()
    state = _load_ijepa_checkpoint(checkpoint_path, download)["target_encoder"]
    _load_ijepa_weights(encoder, state, "pos_embed", device)
    return encoder


def load_ijepa_context_and_predictor(
    checkpoint_path: Path, device: torch.device, *, download: bool = False
) -> tuple[ViTEncoder, ViTPredictor]:
    """Load the frozen context encoder and predictor from the same Meta checkpoint.

    Set ``download`` to fetch the official checkpoint if the path is missing.
    """
    encoder = _make_ijepa_encoder()
    with torch.device("meta"):
        predictor = ViTPredictor(
            num_patches=encoder.num_patches,
            embed_dim=FEATURE_DIM,
            depth=12,
            num_heads=16,
        )
    checkpoint = _load_ijepa_checkpoint(checkpoint_path, download)
    _load_ijepa_weights(encoder, checkpoint["encoder"], "pos_embed", device)
    _load_ijepa_weights(
        predictor, checkpoint["predictor"], "predictor_pos_embed", device
    )
    return encoder, predictor
