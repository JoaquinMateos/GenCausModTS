# Adapted-source provenance:
# Paper: Chang et al., Causal Disentanglement Based on Hidden Markov Models,
# 2025.
# Official implementation: none wired; paper-faithful diagnostic adapter.
# Status: paper-faithful `ad` diagnostic row (no theorem).

"""CDHM: HMM-VAE with auxiliary labels (diagnostic).

Reference: Chang et al., *Causal Disentanglement Based on Hidden Markov
Models*, 2025 — BibTeX ``changCausalDisentanglementBasedHidden2025``.

A Gaussian VAE is coupled to a discrete hidden Markov chain over latent
regimes.  When labels are present (``batch.context["y"]`` or ``batch.domain``),
a label head is trained jointly; the row is a diagnostic because the source
paper supplies no identifiability theorem.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.causal_representation_learning.methods._temporal import hmm_log_marginal
from gcmts.core.backbones import MLP
from gcmts.typing import AmbiguityClass, Batch

__all__ = ["CDHM"]


class CDHM(LatentTemporalVAE):
    """Hidden-Markov VAE with an optional label classifier."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        n_regimes: int = 3,
        n_labels: int = 0,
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
        self.n_labels = int(n_labels)
        self.regime_head = MLP(latent_dim, self.n_regimes, hidden_dims=hidden_dims)
        self.register_parameter(
            "regime_means", nn.Parameter(torch.zeros(self.n_regimes, latent_dim))
        )
        self.register_parameter(
            "regime_logvars", nn.Parameter(torch.zeros(self.n_regimes, latent_dim))
        )
        self.register_parameter(
            "transition_matrix", nn.Parameter(0.5 * torch.eye(latent_dim))
        )
        self.register_buffer(
            "hmm_transition",
            torch.log_softmax(torch.randn(self.n_regimes, self.n_regimes), dim=-1),
        )
        self.register_buffer(
            "hmm_initial", torch.log_softmax(torch.randn(self.n_regimes), dim=-1)
        )
        if self.n_labels:
            self.label_head = MLP(latent_dim, self.n_labels, hidden_dims=hidden_dims)

    def _regime_logits(self, z: Tensor) -> Tensor:
        return self.regime_head(z.reshape(-1, z.shape[-1])).reshape(
            *z.shape[:-1], self.n_regimes
        )

    def _prior(
        self, z_past: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        del context
        last = z_past[:, -1]
        probabilities = torch.softmax(self._regime_logits(last), dim=-1)
        mean = last @ self.transition_matrix.T + probabilities @ self.regime_means
        logvar = probabilities @ self.regime_logvars
        return mean, logvar.clamp(-8.0, 4.0)

    def _labels(self, batch: Batch) -> Tensor | None:
        if self.n_labels == 0:
            return None
        if batch.context is not None and "y" in batch.context:
            value = batch.context["y"]
        elif batch.domain is not None:
            value = batch.domain
        else:
            return None
        value = value.reshape(-1).long()
        if value.max() >= self.n_labels:
            return None
        return value

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del x_recon
        logits = self._regime_logits(z)
        log_emission = torch.log_softmax(logits, dim=-1)
        marginal = hmm_log_marginal(
            log_emission, self.hmm_transition, self.hmm_initial
        ).mean()
        terms = {"aux_hmm": -1e-3 * marginal}
        labels = self._labels(batch)
        if labels is not None and self.n_labels:
            flat = z.reshape(-1, z.shape[-1])
            prediction = self.label_head(flat)
            target = labels
            if target.numel() == flat.shape[0]:
                terms["aux_label"] = nn.functional.cross_entropy(prediction, target)
        return terms

    def identifiability_statement(self) -> str:
        return (
            "CDHM: an HMM prior plus auxiliary labels; the row is a diagnostic "
            "because no identifiability theorem is supplied by the source paper."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.UNKNOWN
