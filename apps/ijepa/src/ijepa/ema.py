"""Exponential moving average for the I-JEPA target encoder."""

from copy import deepcopy

import torch
from torch import nn


class EMA[T: nn.Module]:
    """Track a frozen copy of an online module.

    :param online: Module to track, already placed on its training device.
    :param momentum: Weight of the existing target parameters in each update.
    """

    def __init__(self, online: T, momentum: float = 0.996) -> None:
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must be between 0 and 1.")

        self.online = online
        self.target = deepcopy(online).requires_grad_(False).eval()
        self._momentum = momentum

    @torch.no_grad()
    def update(self, momentum: float | None = None) -> None:
        """Average the target parameters with the current online parameters.

        :param momentum: Weight of the target parameters for this update.
            Defaults to the momentum set at initialization.
        """
        momentum = self._momentum if momentum is None else momentum
        if not 0.0 <= momentum <= 1.0:
            raise ValueError("momentum must be between 0 and 1.")

        online = dict(self.online.named_parameters())
        target = dict(self.target.named_parameters())
        if online.keys() != target.keys() or any(
            (param.shape, param.dtype, param.device)
            != (target[name].shape, target[name].dtype, target[name].device)
            for name, param in online.items()
        ):
            raise ValueError("Online and target parameters must match.")

        for name, param in online.items():
            target[name].lerp_(param, 1.0 - momentum)
