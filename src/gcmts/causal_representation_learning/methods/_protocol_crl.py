"""Shared primitives for the paper-faithful CRL adapters.

The protocol methods differ in their transition prior, their identifiability
penalty and their ambiguity class, but they share the same observation model:
a Gaussian encoder over the (optionally CNN-featurised) observation, a Gaussian
decoder, and a temporal prior on the latent path.  Keeping that machinery in
one place makes the *differences* between methods explicit and prevents the
per-method files from drifting apart in ways that would confound the benchmark.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.causal_representation_learning.base import BaseCausalRepresentationLearner
from gcmts.core.backbones import (
    MLP,
    GaussianHead,
    flatten_sequence,
    gaussian_kl,
    gaussian_reconstruction_nll,
    prepare_context,
    reparameterise,
)
from gcmts.typing import AmbiguityClass, Batch, CausalRepresentationOutput, TensorDict

__all__ = [
    "LatentTemporalVAE",
    "context_tensor",
    "sample_context",
    "linear_dag_from_weights",
    "acyclicity_penalty",
]


def context_tensor(
    context: TensorDict | None,
    n_rows: int,
    *,
    key: str,
    n_classes: int | None = None,
) -> Tensor | None:
    """Return a dense context tensor aligned to ``n_rows`` rows."""

    return prepare_context(context, n_rows, key=key, n_classes=n_classes)


def sample_context(
    context: TensorDict | None,
    n_rows: int,
    *,
    keys: tuple[str, ...] = ("u", "r", "e"),
    n_classes: int | None = None,
) -> Tensor | None:
    """Return the first available regime/domain context as a dense tensor."""

    if context is None:
        return None
    for key in keys:
        value = context_tensor(context, n_rows, key=key, n_classes=n_classes)
        if value is not None:
            return value
    return None


def linear_dag_from_weights(weights: Tensor) -> Tensor:
    """Return the lagged adjacency induced by a linear transition matrix."""

    return weights.detach().abs().unsqueeze(-1)


def acyclicity_penalty(adjacency: Tensor) -> Tensor:
    """NOTEARS-style ``tr(exp(A o A)) - d`` acyclicity penalty."""

    dim = adjacency.shape[-1]
    eye = torch.eye(dim, device=adjacency.device, dtype=adjacency.dtype)
    product = adjacency * adjacency
    power = eye
    term = eye
    for order in range(1, dim + 1):
        power = power @ product
        term = term + power / float(order)
    return torch.trace(term) - float(dim)


class LatentTemporalVAE(BaseCausalRepresentationLearner):
    """Gaussian temporal VAE with a pluggable prior and auxiliary penalties.

    Subclasses override :meth:`_prior` to define ``p(z_t | z_{t-1}, u_t)`` and
    :meth:`_auxiliary` to add identifiability or regime penalties.  The base
    class already provides the observation model, the KL term and the
    reconstruction likelihood used by every protocol method.
    """

    def __init__(
        self,
        *,
        observed_dim: int,
        latent_dim: int,
        u_dim: int = 0,
        hidden_dims: tuple[int, ...] = (128, 128),
        max_lag: int = 1,
        image_shape: tuple[int, int, int] | None = None,
        observation_noise: float = 0.1,
        prior_scale: float = 1.0,
    ) -> None:
        super().__init__(
            observed_dim=observed_dim,
            latent_dim=latent_dim,
            max_lag=max_lag,
            image_shape=image_shape,
        )
        self.u_dim = int(u_dim)
        self.hidden_dims = tuple(hidden_dims)
        self.prior_scale = float(prior_scale)
        input_dim = self.encoder_input_dim(observed_dim) + self.u_dim
        self.encoder = GaussianHead(input_dim, latent_dim, hidden_dims=hidden_dims)
        self.decoder = MLP(latent_dim, observed_dim, hidden_dims=hidden_dims)
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(float(observation_noise) ** 2)).expand(1).clone()
        )
        self.obs_logvar: Tensor
        # KL weight is exposed for the shared trainer's beta warm-up.
        self.kl_weight = 1.0
        self._last_adjacency: Tensor | None = None

    # -- observation model -------------------------------------------------
    def _encode_rows(
        self, x: Tensor, context: TensorDict | None = None
    ) -> tuple[Tensor, tuple[int, int], Tensor | None]:
        features, (batch, time) = self.observation_features(x)
        rows = features.shape[0]
        u = sample_context(context, rows, n_classes=self.u_dim or None)
        if self.u_dim and u is not None:
            features = torch.cat([features, u.to(features.device)], dim=-1)
        elif self.u_dim:
            features = torch.cat(
                [features, torch.zeros(rows, self.u_dim, device=features.device)], dim=-1
            )
        return features, (batch, time), u

    def encode(self, x: Tensor, context: TensorDict | None = None) -> Tensor:
        features, (batch, time), _ = self._encode_rows(x, context)
        mean, logvar = self.encoder(features)
        return reparameterise(mean, logvar).reshape(batch, time, -1)

    def decode(self, z: Tensor) -> Tensor:
        batch, time, dim = z.shape
        out = self.decoder(z.reshape(batch * time, dim))
        return out.reshape(batch, time, self.observed_dim)

    def transition(
        self, z_past: Tensor, context: TensorDict | None = None
    ) -> Tensor:
        mean, _ = self._prior(z_past, context)
        return mean

    # -- prior -------------------------------------------------------------
    def _prior(
        self, z_past: Tensor, context: TensorDict | None = None
    ) -> tuple[Tensor, Tensor]:
        """Default prior: a scaled random walk centred on the last latent."""

        last = z_past[:, -1]
        zeros = torch.zeros_like(last)
        return last, zeros + torch.log(torch.tensor(self.prior_scale, device=last.device))

    # -- forward / loss ----------------------------------------------------
    def forward(self, batch: Batch) -> CausalRepresentationOutput:
        features, (batch_size, time), u = self._encode_rows(batch.x, batch.context)
        mean, logvar = self.encoder(features)
        z_flat = reparameterise(mean, logvar)
        z = z_flat.reshape(batch_size, time, -1)
        x_recon = self.decode(z)

        prior_mean = torch.zeros_like(z)
        prior_logvar = torch.zeros_like(z)
        if time > 1:
            past = z[:, :-1]
            mean_next, logvar_next = self._prior(past, batch.context)
            if mean_next.ndim == 2:
                mean_next = mean_next.unsqueeze(1).expand(-1, past.shape[1], -1)
                logvar_next = logvar_next.unsqueeze(1).expand(-1, past.shape[1], -1)
            prior_mean[:, 1:] = mean_next
            prior_logvar[:, 1:] = logvar_next
        else:
            mean_next, logvar_next = self._prior(z, batch.context)
            prior_mean = mean_next
            prior_logvar = logvar_next
        post_mean = mean.reshape(batch_size, time, -1)
        post_logvar = logvar.reshape(batch_size, time, -1)
        kl = gaussian_kl(
            post_mean.reshape(-1, post_mean.shape[-1]),
            post_logvar.reshape(-1, post_logvar.shape[-1]),
            prior_mean.reshape(-1, prior_mean.shape[-1]),
            prior_logvar.reshape(-1, prior_logvar.shape[-1]),
        )
        aux = self._auxiliary(z, x_recon, batch)
        return CausalRepresentationOutput(
            z=z,
            x_recon=x_recon,
            log_prob=-kl.reshape(batch_size, time).sum(dim=1),
            extras={"kl": kl, "post_mean": post_mean, "post_logvar": post_logvar, "u": u, **aux},
        )

    def loss(self, outputs: CausalRepresentationOutput, batch: Batch) -> dict[str, Tensor]:
        if outputs.x_recon is None or outputs.extras is None:
            raise ValueError("forward output is incomplete")
        recon = gaussian_reconstruction_nll(
            outputs.x_recon.reshape_as(batch.x), batch.x, self.obs_logvar
        )
        kl = outputs.extras["kl"].mean()
        total = recon + self.kl_weight * kl
        terms: dict[str, Tensor] = {"loss": total, "recon": recon, "kl": kl}
        for key, value in outputs.extras.items():
            if key.startswith("aux_") and torch.is_tensor(value):
                total = total + value
                terms[key[4:]] = value
        terms["loss"] = total
        return terms

    def _auxiliary(
        self, z: Tensor, x_recon: Tensor, batch: Batch
    ) -> dict[str, Tensor]:
        del z, x_recon, batch
        return {}

    def get_latent_adjacency(self) -> Tensor | None:
        return self._last_adjacency

    def ambiguity_class(self) -> str:
        return AmbiguityClass.PERM_COMPONENTWISE

    def identifiability_statement(self) -> str:
        return (
            "Gaussian temporal VAE: latent variables are identified up to "
            "permutation and component-wise invertible transforms under the "
            "method-specific assumptions documented in the subclass."
        )



