# Adapted-source provenance:
# Paper: Klindt et al., SlowVAE -- sparse temporal coding with a slow prior,
# 2021.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""SlowVAE: sparse temporal VAE with a Laplace slow prior.

Reference: Klindt et al., *SlowVAE*, 2021 — BibTeX ``klindtSlowVAENeural2021``.

The latent prior is a Laplace distribution on consecutive differences,
``z_t - z_{t-1} ~ Laplace(0, b)``, implemented here through an L1 penalty on
the latent increments.  The sparse temporal prior identifies the sources up to
permutation and component-wise monotone transforms.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["SlowVAE"]


class SlowVAE(LatentTemporalVAE):
    """Sparse temporal VAE with an L1 slow-change prior."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        slow_weight: float = 0.05,
        sparsity: float = 0.01,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.slow_weight = float(slow_weight)
        self.sparsity = float(sparsity)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        slow = torch.zeros((), device=z.device, dtype=z.dtype)
        if z.shape[1] > 1:
            slow = (z[:, 1:] - z[:, :-1]).abs().mean()
        return {
            "aux_slow": self.slow_weight * slow,
            "aux_sparsity": self.sparsity * z.abs().mean(),
        }

    def identifiability_statement(self) -> str:
        return (
            "SlowVAE: a Laplace prior on latent increments plus sparse sources "
            "identifies the sources up to permutation and component-wise "
            "monotone transforms."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
