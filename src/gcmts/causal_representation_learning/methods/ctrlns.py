# Adapted-source provenance:
# Paper: Song et al., Causal Temporal Representation Learning with Unknown
# Nonstationarity (CtrlNS), 2024.
# Official implementation: none wired; this is a paper-faithful adaptation
# built on the shared Gaussian temporal-VAE primitives.
# Status: paper-faithful `ad` adapter.

"""CtrlNS: causal temporal representation learning under sparse regime shifts.

Reference: Song et al., *Causal Temporal Representation Learning with Unknown
Nonstationarity*, 2024 — BibTeX ``songCausalTemporalRepresentation2024``.

The latent transition is a shared linear mechanism plus a regime-specific
*sparse shift* vector,

.. math::
    z_t = A z_{t-1} + b_{r_t} + \\epsilon_t, \\qquad \\|b_r\\|_0 \\ll d .

Regimes are latent.  A classifier over the current latent supplies a soft
regime posterior, the shift vectors are mixed by that posterior, and an L1
penalty on ``b_r`` implements the sparse-shift assumption that identifies the
shared mechanism.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["CtrlNS"]


class CtrlNS(LatentTemporalVAE):
    """Sparse regime-shift temporal VAE."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_regimes: int = 3,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        sparsity: float = 0.05,
        transition_scale: float = 0.6,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_regimes = int(n_regimes)
        self.sparsity = float(sparsity)
        self.register_parameter(
            "transition_matrix",
            nn.Parameter(transition_scale * torch.eye(latent_dim)),
        )
        self.register_parameter(
            "shifts", nn.Parameter(torch.zeros(self.n_regimes, latent_dim))
        )
        self.regime_head = MLP(latent_dim, self.n_regimes, hidden_dims=hidden_dims)
        self.shift_head = MLP(latent_dim, self.n_regimes, hidden_dims=hidden_dims)
        self._last_adjacency = self.transition_matrix.detach().abs().unsqueeze(-1)

    def _regime_logits(self, z: Tensor) -> Tensor:
        flat = z.reshape(-1, z.shape[-1])
        return self.shift_head(flat).reshape(*z.shape[:-1], self.n_regimes)

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        logits = self._regime_logits(last)
        probabilities = torch.softmax(logits, dim=-1)
        shift = probabilities @ self.shifts
        mean = last @ self.transition_matrix.T + shift
        logvar = torch.zeros_like(mean)
        return mean, logvar

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        logits = self._regime_logits(z)
        probabilities = torch.softmax(logits, dim=-1)
        entropy = -(probabilities.clamp_min(1e-8).log() * probabilities).sum(-1).mean()
        sparse = self.shifts.abs().mean()
        self._last_adjacency = self.transition_matrix.detach().abs().unsqueeze(-1)
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_regime_entropy": 1e-3 * entropy,
        }

    def identifiability_statement(self) -> str:
        return (
            "CtrlNS: shared linear transition plus sparse regime shifts; under "
            "nonstationary regimes and sufficient regime diversity the latent "
            "mechanism is identified up to permutation and component-wise "
            "invertible transforms."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
