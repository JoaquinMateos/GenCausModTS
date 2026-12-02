"""Shared helpers for the paper-faithful CTEE adapters."""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.typing import Batch

__all__ = ["actions", "lagged_actions", "expand_action", "observation_head"]


def actions(batch: Batch, treatment_dim: int) -> Tensor:
    """Return the factual treatment sequence as ``(B, T, A)`` float."""

    value = None
    if batch.context is not None and "A" in batch.context:
        value = batch.context["A"]
    if value is None:
        return torch.zeros(
            batch.x.shape[0], batch.x.shape[1], treatment_dim, device=batch.x.device
        )
    value = value.float().to(batch.x.device)
    if value.ndim == 2:
        value = value.unsqueeze(1).expand(-1, batch.x.shape[1], -1)
    return value


def lagged_actions(value: Tensor) -> Tensor:
    """Shift the action sequence by one step, padding with zero."""

    return torch.cat([torch.zeros_like(value[:, :1]), value[:, :-1]], dim=1)


def expand_action(value: Tensor, horizon: int) -> Tensor:
    """Broadcast a scalar or per-step action to ``(B, horizon, A)``."""

    if value.ndim == 1:
        value = value.unsqueeze(-1)
    if value.ndim == 2:
        value = value.unsqueeze(1)
    if value.shape[1] == 1 and horizon > 1:
        value = value.expand(-1, horizon, -1)
    return value.float()


def observation_head(dim: int, hidden: int = 128) -> torch.nn.Module:
    from gcmts.core.backbones import MLP

    return MLP(dim, dim, hidden_dims=(hidden, hidden))
