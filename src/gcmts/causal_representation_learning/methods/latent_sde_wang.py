# Adapted-source provenance:
# Paper: Wang et al., Disentangling Continuous-Time Latent Dynamics, 2026.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""Latent SDE (Wang): causal continuous-time latent dynamics (diagnostic).

Reference: Wang et al., *Disentangling Continuous-Time Latent Dynamics*, 2026 —
BibTeX ``yuanyuanwangDisentanglingContinuousTimeLatent2026``.

A latent SDE with a *causal* drift: the drift matrix is constrained to a DAG
and the diffusion is diagonal.  The row is a diagnostic because the continuous-
time causal identification result requires a known observation map and a
non-degenerate diffusion, which the shared C4 suites do not both guarantee.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import (
    LatentTemporalVAE,
    acyclicity_penalty,
)
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["LatentSDEWang"]


class LatentSDEWang(LatentTemporalVAE):
    """Latent SDE with a causal drift and a sparse DAG penalty."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        dt: float = 0.1,
        diffusion: float = 0.2,
        sparsity: float = 0.01,
        acyclicity: float = 0.5,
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
        self.sparsity = float(sparsity)
        self.acyclicity = float(acyclicity)
        self.register_parameter(
            "causal_matrix", nn.Parameter(0.05 * torch.randn(latent_dim, latent_dim))
        )
        self.nonlinear_drift = MLP(latent_dim, latent_dim, hidden_dims=hidden_dims)
        self._last_adjacency = self.causal_matrix.detach().abs().unsqueeze(-1)

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        drift = last @ self.causal_matrix.T + self.nonlinear_drift(last)
        mean = last + drift * self.dt
        logvar = torch.full_like(mean, math.log(max(self.diffusion**2 * self.dt, 1e-8)))
        return mean, logvar

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del z, x_recon, batch
        sparse = self.causal_matrix.abs().mean()
        acyclic = acyclicity_penalty(self.causal_matrix)
        self._last_adjacency = self.causal_matrix.detach().abs().unsqueeze(-1)
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_acyclicity": self.acyclicity * acyclic.abs(),
        }

    def identifiability_statement(self) -> str:
        return (
            "Latent SDE (Wang): continuous-time causal drift with a DAG "
            "constraint; diagnostic only because the shared C4 protocol does not "
            "guarantee the non-degenerate diffusion required by the theorem."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.MARKOV_EQUIVALENCE
