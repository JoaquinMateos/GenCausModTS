# Adapted-source provenance:
# Paper: CaRiNG -- Causal Representation learning with Non-invertible
# Generators.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""CaRiNG: causal representation learning with a non-invertible generator.

Reference: CaRiNG — BibTeX ``caringCausalRepresentationNonInvertible`` (CRL
I.A.1 branch of the review).

When the observation map is rank deficient, the instantaneous frame alone does
not identify the sources.  CaRiNG augments the observation with a short time-lag
context (``context["lags"]``), which restores the missing directions, and
decodes through a low-rank generator.  The encoder consumes both the frame and
its lags.
"""

from __future__ import annotations

import torch
from torch import Tensor

from gcmts.causal_representation_learning.methods._protocol_crl import LatentTemporalVAE
from gcmts.core.backbones import GaussianHead, flatten_sequence, reparameterise
from gcmts.typing import AmbiguityClass, Batch, CausalRepresentationOutput

__all__ = ["CaRiNG"]


class CaRiNG(LatentTemporalVAE):
    """Time-lag augmented VAE for non-invertible observation maps."""

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        lag_dim: int = 0,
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
        self.lag_dim = int(lag_dim)
        if self.lag_dim:
            self.encoder = GaussianHead(
                self.encoder_input_dim(observed_dim) + self.lag_dim,
                latent_dim,
                hidden_dims=hidden_dims,
            )

    def _encode_rows(
        self, x: Tensor, context: dict[str, Tensor] | None = None
    ) -> tuple[Tensor, tuple[int, int], Tensor | None]:
        features, (batch, time) = self.observation_features(x)
        lag = None
        if context is not None and "lags" in context:
            lag = context["lags"]
            if lag.ndim == 3:
                lag = lag.reshape(-1, lag.shape[-1])
            if lag.shape[-1] != self.lag_dim:
                raise ValueError(
                    f"Expected lag_dim={self.lag_dim}, got {lag.shape[-1]}."
                )
            features = torch.cat([features, lag.to(features.device)], dim=-1)
        elif self.lag_dim:
            features = torch.cat(
                [features, torch.zeros(features.shape[0], self.lag_dim, device=features.device)],
                dim=-1,
            )
        return features, (batch, time), None

    def forward(self, batch: Batch) -> CausalRepresentationOutput:
        features, (batch_size, time), _ = self._encode_rows(batch.x, batch.context)
        mean, logvar = self.encoder(features)
        z = reparameterise(mean, logvar).reshape(batch_size, time, -1)
        x_recon = self.decode(z)
        post_mean = mean.reshape(batch_size, time, -1)
        post_logvar = logvar.reshape(batch_size, time, -1)
        kl = (0.5 * (post_mean.pow(2) + post_logvar.exp() - 1.0 - post_logvar)).sum(-1)
        return CausalRepresentationOutput(
            z=z,
            x_recon=x_recon,
            log_prob=-kl.sum(dim=1),
            extras={"kl": kl, "post_mean": post_mean, "post_logvar": post_logvar},
        )

    def identifiability_statement(self) -> str:
        return (
            "CaRiNG: a rank-deficient observation map plus a time-lag context; "
            "the lagged system restores the missing directions and identifies "
            "the sources up to permutation and component-wise transforms."
        )

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE
