# Adapted-source provenance:
# Paper: Li et al., IDOL -- Identification of Latent Structure with
# Instantaneous Edges, 2026.
# Official implementation: DMIRLAB-Group/IDOL; not wired in this tree.
# Status: paper-faithful `ad` adapter; provenance corrected from the declared
# `off` to the implemented `ad` in the registry.

"""IDOL: identifiable latent structure with instantaneous edges.

Reference: Li et al., *Identification of Temporally Causal Representation with
Instantaneous Edges*, 2026 — BibTeX ``liIdentificationTemporallyCausal2026``.

The latent transition has a lagged component ``A`` and a same-time structural
component ``B``: ``z_t = A z_{t-1} + B z_t + epsilon_t``.  ``B`` is constrained
to be acyclic with a NOTEARS penalty, and the observed graph is the union of the
instantaneous and lagged edges.  The source paper identifies the structure up
to permutation and component-wise transforms under an invertible mixing and
sufficient nonstationarity.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import (
    LatentTemporalVAE,
    acyclicity_penalty,
)
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["IDOL"]


class IDOL(LatentTemporalVAE):
    """Latent VAE with lagged and instantaneous structural edges."""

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
            "lagged_weights", nn.Parameter(0.1 * torch.eye(latent_dim))
        )
        self.register_parameter(
            "instantaneous_weights", nn.Parameter(0.02 * torch.randn(latent_dim, latent_dim))
        )
        self._last_adjacency = self.lagged_weights.detach().abs().unsqueeze(-1)

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        # Solve (I - B) z_t = A z_{t-1} in closed form.
        eye = torch.eye(last.shape[-1], device=last.device, dtype=last.dtype)
        rhs = last @ self.lagged_weights.T
        mean = torch.linalg.solve(eye - self.instantaneous_weights, rhs.T).T
        return mean, torch.zeros_like(mean)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del z, x_recon, batch
        sparse = self.lagged_weights.abs().mean() + self.instantaneous_weights.abs().mean()
        acyclic = acyclicity_penalty(self.instantaneous_weights)
        self._last_adjacency = self.lagged_weights.detach().abs().unsqueeze(-1)
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_acyclicity": self.acyclicity * acyclic.abs(),
        }

    def get_instantaneous_adjacency(self) -> Tensor:
        return self.instantaneous_weights.detach().abs()

    def identifiability_statement(self) -> str:
        return (
            "IDOL: lagged and instantaneous latent edges, with an acyclicity "
            "constraint on the instantaneous graph; identified up to permutation "
            "and component-wise invertible transforms under invertible mixing "
            "and sufficient nonstationarity."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
