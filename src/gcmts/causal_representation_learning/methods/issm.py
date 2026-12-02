# Adapted-source provenance:
# Paper: Nejat et al., iSSM -- intervention-aware state-space models, 2024.
# Official implementation: amin-nejat/issm; not wired in this tree.
# Status: paper-faithful `ad` adapter.

"""iSSM: intervention-aware state-space model for visual releases.

Reference: Nejat et al., *iSSM*, 2024 — BibTeX ``nejatInterventionAwareStateSpace``
(CRL I.D visual branch).

A latent linear-Gaussian state-space model is driven by the known intervention
targets ``I_t``: ``z_t = A z_{t-1} + B I_t + epsilon_t``.  The decoder renders
the observation and an auxiliary target head predicts ``I_t`` from ``z_t``.
Known targets make the latent state identifiable up to permutation and
element-wise monotone transforms.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["iSSM"]


class iSSM(LatentTemporalVAE):
    """Intervention-conditioned latent state-space VAE."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_targets: int,
        image_shape: tuple[int, int, int] | None = None,
        hidden_dims: tuple[int, ...] = (128, 128),
        transition_scale: float = 0.7,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_targets = int(n_targets)
        self.register_parameter(
            "transition_matrix", nn.Parameter(transition_scale * torch.eye(latent_dim))
        )
        self.register_parameter(
            "intervention_effect",
            nn.Parameter(0.05 * torch.randn(latent_dim, self.n_targets)),
        )
        self.target_head = MLP(latent_dim, self.n_targets, hidden_dims=hidden_dims)
        self._last_adjacency = self.transition_matrix.detach().abs().unsqueeze(-1)

    def _interventions(self, batch: Batch) -> Tensor | None:
        if batch.context is None or "I" not in batch.context:
            return None
        value = batch.context["I"]
        if value.ndim == 2:
            value = value.unsqueeze(0).expand(batch.x.shape[0], -1, -1)
        return value.float().to(batch.x.device)

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        last = z_past[:, -1]
        mean = last @ self.transition_matrix.T
        if context is not None and "I" in context:
            interventions = context["I"]
            if interventions.ndim == 3:
                # Align the target at the predicted step with the transition.
                step = min(z_past.shape[1], interventions.shape[1] - 1)
                effect = interventions[:, step : step + 1] @ self.intervention_effect.T
                mean = mean + effect.squeeze(1) if effect.shape[0] == mean.shape[0] else mean
        return mean, torch.zeros_like(mean)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon
        self._last_adjacency = self.transition_matrix.detach().abs().unsqueeze(-1)
        targets = self._interventions(batch)
        if targets is None:
            return {}
        # Predict I_t from z_t; the target is known and is the intervention
        # supervision used by iSSM.
        logits = self.target_head(z)
        target = targets[:, : z.shape[1]]
        return {"aux_target": F.binary_cross_entropy_with_logits(logits, target)}

    def identifiability_statement(self) -> str:
        return (
            "iSSM: a linear-Gaussian state-space model driven by known "
            "intervention targets; the state is identified up to permutation "
            "and element-wise monotone transforms."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
