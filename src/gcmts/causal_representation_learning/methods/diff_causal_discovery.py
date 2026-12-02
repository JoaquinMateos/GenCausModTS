# Adapted-source provenance:
# Paper: Differentiable Causal Discovery with latent variables, 2024.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""Differentiable causal discovery with a hierarchical latent DAG (diagnostic).

Reference: Prashant et al., *Differentiable Causal Discovery*, 2024 — BibTeX
``prashantDifferentiableCausalDiscovery2024``.

The latent vector is split into two hierarchical levels.  Each level has a
learned structural matrix with a NOTEARS acyclicity penalty, and a cross-level
matrix links the coarse level to the fine level.  The row is a diagnostic: the
hierarchical latent graph is not identified by the source model without extra
assumptions.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import (
    LatentTemporalVAE,
    acyclicity_penalty,
)
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["DiffCausalDiscovery"]


class DiffCausalDiscovery(LatentTemporalVAE):
    """Two-level latent DAG with differentiable acyclicity constraints."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        sparsity: float = 0.01,
        acyclicity: float = 1.0,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.coarse_dim = max(1, latent_dim // 2)
        self.fine_dim = latent_dim - self.coarse_dim
        self.sparsity = float(sparsity)
        self.acyclicity = float(acyclicity)
        self.register_parameter(
            "coarse_weights", nn.Parameter(0.02 * torch.randn(self.coarse_dim, self.coarse_dim))
        )
        self.register_parameter(
            "fine_weights", nn.Parameter(0.02 * torch.randn(self.fine_dim, self.fine_dim))
        )
        self.register_parameter(
            "cross_weights",
            nn.Parameter(0.02 * torch.randn(self.fine_dim, self.coarse_dim)),
        )
        self._last_adjacency = None

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        coarse = last[:, : self.coarse_dim]
        fine = last[:, self.coarse_dim :]
        coarse_next = coarse @ self.coarse_weights.T
        fine_next = fine @ self.fine_weights.T + coarse_next @ self.cross_weights.T
        return torch.cat([coarse_next, fine_next], dim=-1), torch.zeros_like(last)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del z, x_recon, batch
        sparse = (
            self.coarse_weights.abs().mean()
            + self.fine_weights.abs().mean()
            + self.cross_weights.abs().mean()
        )
        acyclic = acyclicity_penalty(self.coarse_weights) + acyclicity_penalty(
            self.fine_weights
        )
        adjacency = torch.zeros(
            self.latent_dim, self.latent_dim, device=self.coarse_weights.device
        )
        adjacency[: self.coarse_dim, : self.coarse_dim] = self.coarse_weights.abs()
        adjacency[self.coarse_dim :, self.coarse_dim :] = self.fine_weights.abs()
        adjacency[self.coarse_dim :, : self.coarse_dim] = self.cross_weights.abs()
        self._last_adjacency = adjacency.detach().unsqueeze(-1)
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_acyclicity": self.acyclicity * acyclic.abs(),
        }

    def identifiability_statement(self) -> str:
        return (
            "Differentiable causal discovery: a two-level latent DAG with "
            "acyclicity penalties; diagnostic only."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.MARKOV_EQUIVALENCE
