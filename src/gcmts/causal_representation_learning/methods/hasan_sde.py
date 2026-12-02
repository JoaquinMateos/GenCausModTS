# Adapted-source provenance:
# Paper: Hasan et al., Latent SDEs for disentangled representation learning.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""Hasan latent SDE: Euler--Maruyama latent SDE with an isometry penalty.

Reference: Hasan et al., *Latent SDEs* — BibTeX
``hasanLatentSDEsDisentangled`` (CRL I.A.2 latent sub-block).

The latent path follows ``dz = f(z) dt + g dW`` and is decoded to the
observation.  The identification argument uses an isometry between the latent
and observation metrics, implemented here as a penalty that pushes the
decoder Jacobian towards a semi-orthogonal matrix.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["HasanSDE"]


class HasanSDE(LatentTemporalVAE):
    """Latent SDE VAE with a learned drift and an isometry regulariser."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        dt: float = 0.1,
        diffusion: float = 0.15,
        isometry_weight: float = 0.01,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.dt = float(dt)
        self.diffusion = float(diffusion)
        self.isometry_weight = float(isometry_weight)
        self.drift = MLP(latent_dim, latent_dim, hidden_dims=hidden_dims)
        self._last_adjacency = None
        self._forward_count = 0

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        mean = last + self.drift(last) * self.dt
        logvar = torch.full_like(mean, math.log(max(self.diffusion**2 * self.dt, 1e-8)))
        return mean, logvar

    def _isometry_penalty(self, z: Tensor) -> Tensor:
        if self.observed_dim < self.latent_dim:
            return torch.zeros((), device=z.device, dtype=z.dtype)
        sample = z.reshape(-1, z.shape[-1])[:4].detach()
        jacobians = []
        for index in range(sample.shape[0]):
            point = sample[index].detach().requires_grad_(True)
            jacobians.append(
                torch.autograd.functional.jacobian(
                    lambda value: self.decode(value.reshape(1, 1, -1)).reshape(-1),
                    point,
                )
            )
        jacobian = torch.stack(jacobians, dim=0)  # (N, D, d)
        gram = torch.einsum("ndi,ndj->nij", jacobian, jacobian).mean(dim=0)
        eye = torch.eye(self.latent_dim, device=z.device, dtype=z.dtype)
        return (gram - eye).pow(2).mean()

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        self._forward_count += 1
        # The decoder Jacobian is expensive; evaluate it periodically during
        # training and always at evaluation time.
        if self.training and self._forward_count % 10 != 0:
            return {"aux_isometry": torch.zeros((), device=z.device, dtype=z.dtype)}
        return {"aux_isometry": self.isometry_weight * self._isometry_penalty(z)}

    def _drift_jacobian(self, z: Tensor) -> Tensor | None:
        if z.shape[0] == 0:
            return None
        sample = z.reshape(-1, z.shape[-1])[:8].detach()
        jacobians = []
        for index in range(sample.shape[0]):
            point = sample[index].detach().requires_grad_(True)
            jacobians.append(torch.autograd.functional.jacobian(self.drift, point))
        return torch.stack(jacobians, dim=0).abs().mean(dim=0)

    def forward(self, batch: Batch):
        output = super().forward(batch)
        self._last_adjacency = self._drift_jacobian(output.z)
        if self._last_adjacency is not None:
            self._last_adjacency = self._last_adjacency.unsqueeze(-1)
        return output

    def identifiability_statement(self) -> str:
        return (
            "Hasan latent SDE: a latent Euler--Maruyama process with an isometry "
            "between the latent and observation metrics; identified up to "
            "permutation and isometry."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_ISOMETRY
