"""Masked prediction training for I-JEPA."""

import torch
from torch import Tensor
from torch.nn.functional import mse_loss
from torch.optim import Optimizer

from .data import sample_masks
from .ema import EMA
from .model import ViTEncoder, ViTPredictor

__all__ = ["prediction_loss", "sample_masks", "train_step"]


def prediction_loss(
    ema: EMA[ViTEncoder],
    predictor: ViTPredictor,
    images: Tensor,
    context_indices: Tensor,
    target_indices: Tensor,
    *,
    training: bool = True,
) -> Tensor:
    """Compute the prediction loss for a batch or microbatch.

    :param ema: Online encoder and its frozen target copy.
    :param predictor: Model that predicts a target block from encoded context.
    :param images: Image batch of shape ``(batch, channels, height, width)``.
    :param context_indices: Visible patch indices of shape
        ``(batch, visible_patches)``.
    :param target_indices: Hidden patch indices of shape
        ``(batch, target_blocks, target_patches)``.
    :param training: Set the online encoder and predictor to training or evaluation mode.
    :return: Differentiable mean squared L2 distance across target patches.
    """
    ema.online.train(training)
    context = ema.online(images, patch_indices=context_indices)
    if (
        target_indices.ndim != 3
        or target_indices.size(0) != context.size(0)
        or target_indices.numel() == 0
    ):
        raise ValueError("target_indices must have shape (batch, blocks, patches).")

    visible = torch.zeros(
        (context.size(0), ema.online.num_patches),
        dtype=torch.bool,
        device=images.device,
    )
    visible.scatter_(1, context_indices, True)
    if visible.gather(1, target_indices.flatten(1)).any():
        raise ValueError("Context and target patches must be disjoint.")

    ema.target.eval()
    with torch.no_grad():
        target_tokens = ema.target(images)

    predictor.train(training)
    batch_indices = torch.arange(context.size(0), device=images.device)[:, None]
    block_losses = []
    for indices in target_indices.unbind(dim=1):
        predictions = predictor(context, context_indices, indices)
        targets = target_tokens[batch_indices, indices]
        block_losses.append(mse_loss(predictions, targets) * predictions.size(-1))

    loss = torch.stack(block_losses).mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("I-JEPA loss must be finite.")
    return loss


def train_step(
    ema: EMA[ViTEncoder],
    predictor: ViTPredictor,
    optimizer: Optimizer,
    images: Tensor,
    context_indices: Tensor,
    target_indices: Tensor,
) -> Tensor:
    """Train on one batch and update the target encoder after the optimizer step.

    :param ema: Online encoder and its frozen target copy.
    :param predictor: Model that predicts a target block per image.
    :param optimizer: Optimizer for the online encoder and predictor.
    :param images: Image batch of shape ``(batch, channels, height, width)``.
    :param context_indices: Visible patch indices of shape
        ``(batch, visible_patches)``.
    :param target_indices: Hidden patch indices of shape
        ``(batch, target_blocks, target_patches)``.
    :return: Detached mean squared L2 distance across target patches.
    """
    loss = prediction_loss(ema, predictor, images, context_indices, target_indices)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    ema.update()
    return loss.detach()
