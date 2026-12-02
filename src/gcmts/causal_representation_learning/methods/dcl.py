# Adapted-source provenance:
# Paper: DCL -- Dynamical Components Analysis (contrastive temporal encoder).
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""DCL: dynamical components analysis with a temporal contrastive objective.

Reference: DCL, *Dynamical Components Analysis* — BibTeX
``dclDynamicalComponentsAnalysis`` (see the review's CRL I.A.1 branch).

A temporal encoder maps each window to a latent code.  The objective combines
reconstruction with an InfoNCE term that makes ``z_t`` predictive of ``z_{t+k}``
against in-batch negatives, which is the DCL contrastive criterion.  The
resulting components are identified up to a linear demixing.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["DCL"]


class DCL(LatentTemporalVAE):
    """Contrastive temporal encoder with a Gaussian observation model."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
        contrastive_weight: float = 0.1,
        temperature: float = 0.2,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim or observed_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.contrastive_weight = float(contrastive_weight)
        self.temperature = float(temperature)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        if z.shape[1] < 2:
            return {"aux_contrastive": torch.zeros((), device=z.device)}
        # Predict the next latent from the current one; negatives are the other
        # trajectories in the batch (the DCL temporal contrastive criterion).
        anchor = torch.nn.functional.normalize(z[:, :-1], dim=-1)
        target = torch.nn.functional.normalize(z[:, 1:], dim=-1)
        logits = torch.einsum("btd,ctd->btc", anchor, target) / self.temperature
        labels = torch.arange(z.shape[0], device=z.device)
        loss = torch.zeros((), device=z.device)
        for t in range(logits.shape[1]):
            loss = loss + torch.nn.functional.cross_entropy(logits[:, t], labels)
        loss = loss / max(logits.shape[1], 1)
        return {"aux_contrastive": self.contrastive_weight * loss}

    def identifiability_statement(self) -> str:
        return (
            "DCL: temporal contrastive prediction identifies the dynamical "
            "components up to a linear demixing."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.LINEAR_DEMIXING
