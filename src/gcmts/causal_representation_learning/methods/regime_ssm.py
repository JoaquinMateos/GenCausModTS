# Adapted-source provenance:
# Paper: Hiremath et al., Learning Nonlinear Regime-Switching State-Space
# Models, 2026.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row.

"""Regime-SSM: nonlinear regime-switching state-space model (diagnostic).

Reference: Hiremath et al., *Learning Nonlinear Regime-Switching State-Space
Models*, 2026 — BibTeX ``prakulsunilhiremathLearningNonlinearRegime2026``.

A GRU carries the latent state across time and a categorical head infers the
active regime.  The transition mean is the GRU prediction and a temporal
smoothness penalty discourages implausible regime switching.  The row is a
diagnostic: it has no latent-identifiability theorem.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["RegimeSSM"]


class RegimeSSM(LatentTemporalVAE):
    """GRU-backed nonlinear regime-switching state-space VAE."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_regimes: int = 3,
        hidden_dims: tuple[int, ...] = (128, 128),
        image_shape: tuple[int, int, int] | None = None,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            u_dim=0,
            hidden_dims=hidden_dims,
            image_shape=image_shape,
        )
        self.n_regimes = int(n_regimes)
        self.gru = nn.GRU(latent_dim, latent_dim, batch_first=True)
        self.regime_head = MLP(latent_dim, self.n_regimes, hidden_dims=hidden_dims)
        self.regime_means = nn.Parameter(torch.zeros(self.n_regimes, latent_dim))

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        hidden, _ = self.gru(z_past)
        logits = self.regime_head(hidden)
        probabilities = torch.softmax(logits, dim=-1)
        mean = hidden + probabilities @ self.regime_means
        return mean, torch.zeros_like(mean)

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon, batch
        logits = self.regime_head(z)
        probabilities = torch.softmax(logits, dim=-1)
        if z.shape[1] > 1:
            smooth = (
                probabilities[:, 1:].clamp_min(1e-8).log()
                - probabilities[:, :-1].clamp_min(1e-8).log()
            ).pow(2).mean()
        else:
            smooth = torch.zeros((), device=z.device)
        entropy = -(probabilities.clamp_min(1e-8).log() * probabilities).sum(-1).mean()
        return {"aux_smoothness": 1e-3 * smooth, "aux_entropy": 1e-3 * entropy}

    def identifiability_statement(self) -> str:
        return (
            "Regime-SSM: a nonlinear GRU transition with a discrete regime head; "
            "diagnostic only (no latent identifiability theorem)."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.UNKNOWN
