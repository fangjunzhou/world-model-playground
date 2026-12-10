"""Vision Transformer encoder and predictor for I-JEPA."""

from math import isqrt, tau

import torch
from torch import Tensor, nn
from torch.nn.functional import embedding


def _patch_positions(grid_size: int, embed_dim: int) -> Tensor:
    """Build fixed 2D sine-cosine embeddings for a square patch grid.

    Frequencies start at a quarter cycle across each axis and double up to
    the patch grid's Nyquist limit. Higher frequencies use that limit.

    :param grid_size: Number of patches along each side of the grid.
    :param embed_dim: Embedding width, a positive multiple of four.
    :return: Position embeddings of shape ``(grid_size**2, embed_dim)`` in
        row-major patch order.
    """
    quarter_dim = embed_dim // 4
    intervals = grid_size - 1
    max_quarter_cycles = 2 * intervals
    dyadic_count = min(quarter_dim, max_quarter_cycles.bit_length())
    # Count quarter-cycles so the Nyquist limit and phase wrap use integer arithmetic.
    quarter_cycles = [2**i for i in range(dyadic_count)]
    quarter_cycles.extend([max_quarter_cycles] * (quarter_dim - dyadic_count))
    frequencies = torch.tensor(quarter_cycles, dtype=torch.long)
    period = max(1, 4 * intervals)
    phase_steps = (torch.arange(grid_size)[:, None] * frequencies) % period
    angles = phase_steps.to(torch.float32) * (tau / period)
    axis_positions = torch.cat((angles.sin(), angles.cos()), dim=-1)
    return torch.cat(
        (
            axis_positions.repeat(grid_size, 1),
            axis_positions.repeat_interleave(grid_size, dim=0),
        ),
        dim=-1,
    )


def _vit_blocks(embed_dim: int, depth: int, num_heads: int) -> nn.ModuleList:
    """Build independently initialized pre-norm transformer blocks.

    :param embed_dim: Feature width of each token.
    :param depth: Number of transformer blocks.
    :param num_heads: Number of self-attention heads per block.
    :return: Batch-first transformer blocks in execution order.
    """
    return nn.ModuleList(
        nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            dropout=0.0,
            activation="gelu",
            layer_norm_eps=1e-6,
            batch_first=True,
            norm_first=True,
        )
        for _ in range(depth)
    )


class ViTEncoder(nn.Module):
    """Encode patches from a fixed-size square image with a Vision Transformer.

    :param image_size: Image height and width in pixels, divisible by ``patch_size``.
    :param patch_size: Height and width of each non-overlapping patch in pixels.
    :param in_channels: Number of input image channels.
    :param embed_dim: Feature width per patch, a positive multiple of four.
    :param depth: Number of transformer blocks.
    :param num_heads: Number of self-attention heads per block, a positive
        divisor of ``embed_dim``.
    """

    pos_embed: Tensor

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        if image_size <= 0 or patch_size <= 0 or image_size % patch_size:
            raise ValueError("image_size must be a positive multiple of patch_size.")
        if embed_dim <= 0 or embed_dim % 4:
            raise ValueError("embed_dim must be a positive multiple of four.")
        if num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("num_heads must be a positive divisor of embed_dim.")
        if depth <= 0 or in_channels <= 0:
            raise ValueError("depth and in_channels must be positive.")

        self.image_size = image_size
        grid_size = image_size // patch_size
        self.num_patches = grid_size**2
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size
        )

        self.register_buffer(
            "pos_embed", _patch_positions(grid_size, embed_dim), persistent=False
        )
        self.blocks = _vit_blocks(embed_dim, depth, num_heads)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward(self, images: Tensor, patch_indices: Tensor | None = None) -> Tensor:
        """Encode all image patches or select visible patches before attention.

        :param images: Tensor of shape ``(batch, channels, height, width)`` at
            the configured channel count and resolution.
        :param patch_indices: Optional zero-based row-major patch indices of
            shape ``(batch, visible_patches)``. Use ``torch.long`` on the same
            device as ``images``.
        :return: Features of shape ``(batch, encoded_patches, embed_dim)`` in
            the supplied index order, or in row-major order for the full grid.
        :raises ValueError: If the image or patch index tensor has an invalid shape.
        """
        channels = self.patch_embed.in_channels
        size = self.image_size
        if images.ndim != 4 or images.shape[1:] != (channels, size, size):
            raise ValueError(
                f"images must have shape (batch, {channels}, {size}, {size})."
            )

        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        tokens = tokens + self.pos_embed.to(dtype=tokens.dtype)
        if patch_indices is not None:
            if (
                patch_indices.ndim != 2
                or patch_indices.size(0) != images.size(0)
                or patch_indices.size(1) == 0
            ):
                raise ValueError(
                    "patch_indices must have shape (batch, visible_patches)."
                )
            indices = patch_indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
            tokens = tokens.gather(dim=1, index=indices)

        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)


class ViTPredictor(nn.Module):
    """Predict target patch embeddings from visible patch embeddings.

    :param num_patches: Total patch count on the encoder's square grid.
    :param embed_dim: Feature width of the encoder's patch embeddings.
    :param predictor_embed_dim: Internal feature width, a positive multiple of four.
    :param depth: Number of transformer blocks.
    :param num_heads: Number of self-attention heads per block, a positive
        divisor of ``predictor_embed_dim``.
    """

    pos_embed: Tensor

    def __init__(
        self,
        num_patches: int,
        embed_dim: int = 768,
        predictor_embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 12,
    ) -> None:
        super().__init__()
        grid_size = isqrt(num_patches)
        if grid_size == 0 or grid_size**2 != num_patches:
            raise ValueError("num_patches must be a positive square.")
        if predictor_embed_dim <= 0 or predictor_embed_dim % 4:
            raise ValueError("predictor_embed_dim must be a positive multiple of four.")
        if num_heads <= 0 or predictor_embed_dim % num_heads:
            raise ValueError(
                "num_heads must be a positive divisor of predictor_embed_dim."
            )
        if embed_dim <= 0 or depth <= 0:
            raise ValueError("embed_dim and depth must be positive.")

        self.input_proj = nn.Linear(embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.empty(predictor_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer(
            "pos_embed",
            _patch_positions(grid_size, predictor_embed_dim),
            persistent=False,
        )
        self.blocks = _vit_blocks(predictor_embed_dim, depth, num_heads)
        self.norm = nn.LayerNorm(predictor_embed_dim, eps=1e-6)
        self.output_proj = nn.Linear(predictor_embed_dim, embed_dim)

    def forward(
        self, context: Tensor, context_indices: Tensor, target_indices: Tensor
    ) -> Tensor:
        """Predict a batch of target blocks from encoded context patches.

        Both index tensors use zero-based row-major patch indices and must be
        ``torch.long`` on the context device. Call once per target block to
        predict multiple blocks from the same context.

        :param context: Encoded visible patches of shape
            ``(batch, visible_patches, embed_dim)``.
        :param context_indices: Indices of shape ``(batch, visible_patches)`` in
            the same order as the embeddings in ``context``.
        :param target_indices: Indices of shape ``(batch, target_patches)`` for
            one target block per image.
        :return: Predicted features of shape ``(batch, target_patches, embed_dim)``
            in the supplied target index order.
        :raises ValueError: If an input has an invalid shape or an empty patch
            sequence.
        """
        embed_dim = self.input_proj.in_features
        if context.ndim != 3 or context.size(-1) != embed_dim:
            raise ValueError(
                f"context must have shape (batch, visible_patches, {embed_dim})."
            )
        if context_indices.shape != context.shape[:2] or context.size(1) == 0:
            raise ValueError(
                "context_indices must match the nonempty context patch sequence."
            )
        if (
            target_indices.ndim != 2
            or target_indices.size(0) != context.size(0)
            or target_indices.size(1) == 0
        ):
            raise ValueError("target_indices must have shape (batch, target_patches).")

        context = self.input_proj(context)
        positions = self.pos_embed.to(dtype=context.dtype)
        context = context + embedding(context_indices, positions)
        targets = self.mask_token.to(dtype=context.dtype) + embedding(
            target_indices, positions
        )
        tokens = torch.cat((context, targets), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.output_proj(self.norm(tokens[:, context.size(1) :]))
