# Adapted-source provenance:
# Paper: Halva et al., Disentangling Identifiable Features from Noisy Data with
# Structured Autoencoders (SNICA), 2021.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""SNICA: sparse nonstationary independent component analysis.

Reference: Halva et al., *Disentangling Identifiable Features from Noisy Data
with Structured Autoencoders*, 2021 — BibTeX
``hermannihalvaDisentanglingIdentifiableFeatures2021``.

A nonlinear encoder/decoder is trained with a sparse source prior (an L1
surrogate for the super-Gaussian source density) and a temporal smoothness
penalty on consecutive latents.  The sparse temporal prior removes the
rotational ambiguity of ordinary nonlinear ICA.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["SNICA"]


class SNICA(LatentTemporalVAE):
    """Sparse-source temporal VAE."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        sparsity: float = 0.05,
        smoothness: float = 0.01,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim or observed_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.sparsity = float(sparsity)
        self.smoothness = float(smoothness)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        # L1 is the convex surrogate for the super-Gaussian source prior.
        sparse = z.abs().mean()
        smooth = torch.zeros((), device=z.device)
        if z.shape[1] > 1:
            smooth = (z[:, 1:] - z[:, :-1]).pow(2).mean()
        return {
            "aux_sparsity": self.sparsity * sparse,
            "aux_smoothness": self.smoothness * smooth,
        }

    def identifiability_statement(self) -> str:
        return (
            "SNICA: sparse super-Gaussian sources plus temporal smoothness "
            "identify the sources up to permutation and component-wise "
            "invertible transforms."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
