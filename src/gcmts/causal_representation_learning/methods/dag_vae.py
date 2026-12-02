# Adapted-source provenance:
# Paper: Spuler et al., Disentangling Regional Impacts with a Physics-Informed
# Latent DAG (DAG-VAE), 2026.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""DAG-VAE: physics-informed latent DAG (diagnostic).

Reference: Spuler et al., *Disentangling Regional Impacts with a
Physics-Informed Latent DAG*, 2026 — BibTeX
``spulerDisentanglingRegionalImpacts2026``.

The latent transition is a linear structural equation ``z_t = W z_{t-1} +
epsilon_t`` with a NOTEARS acyclicity penalty on ``W``.  The resulting weighted
adjacency is exposed as the method's graph object.  The row is a diagnostic
because the source model is physics-informed and has no general identification
theorem.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import (
    LatentTemporalVAE,
    acyclicity_penalty,
)
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["DAGVAE"]


class DAGVAE(LatentTemporalVAE):
    """Linear latent-DAG temporal VAE with an acyclicity penalty."""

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
        self.sparsity = float(sparsity)
        self.acyclicity = float(acyclicity)
        self.register_parameter(
            "dag_weights", nn.Parameter(0.05 * torch.randn(latent_dim, latent_dim))
        )
        self._last_adjacency = self.dag_weights.detach().abs().unsqueeze(-1)

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        mean = last @ self.dag_weights.T
        return mean, torch.zeros_like(mean)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del z, x_recon, batch
        sparse = self.dag_weights.abs().mean()
        acyclic = acyclicity_penalty(self.dag_weights)
        self._last_adjacency = self.dag_weights.detach().abs().unsqueeze(-1)
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_acyclicity": self.acyclicity * acyclic.abs(),
        }

    def identifiability_statement(self) -> str:
        return (
            "DAG-VAE: a linear latent DAG with a NOTEARS acyclicity penalty; "
            "diagnostic only, and the graph is reported up to permutation."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
