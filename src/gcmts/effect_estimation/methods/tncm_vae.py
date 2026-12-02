# Adapted-source provenance:
# Paper: TNCM-VAE -- Temporal Neural Causal Model VAE.
# Official implementation: none wired; paper-faithful `ad` adapter.
# Status: paper-faithful `ad` adapter.

"""TNCM-VAE: temporal neural causal model with an AR(1)/OU mechanism.

Reference: TNCM-VAE — BibTeX ``tncmVAETemporalNeuralCausal`` (C8 diagnostic).

The latent state follows the known mechanism
``z_t = A z_{t-1} + B a_t + epsilon_t``.  A Gaussian encoder infers the
posterior path, the mechanism supplies the prior, and an AR(1)/OU decoder maps
the latent to the observation.  Counterfactuals share the abducted exogenous
noise ``epsilon`` and the initial state, which is the exact L3 construction.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gcmts.core.backbones import MLP, GaussianHead, gaussian_kl
from gcmts.effect_estimation.base import BaseEffectEstimator
from gcmts.effect_estimation.methods._protocol_ctee import actions, expand_action
from gcmts.typing import Batch, CounterfactualOutput

__all__ = ["TNCMVAE"]


class TNCMVAE(BaseEffectEstimator):
    """Latent AR(1)/OU causal model with shared-noise counterfactuals."""

    def __init__(
        self,
        *,
        observed_dim: int,
        treatment_dim: int = 1,
        latent_dim: int = 8,
        hidden_dims: tuple[int, ...] = (128, 128),
        obs_noise: float = 0.1,
        transition_scale: float = 0.7,
        sparsity: float = 0.01,
    ) -> None:
        super().__init__(observed_dim=observed_dim, treatment_dim=treatment_dim)
        self.state_dim = int(latent_dim)
        self.sparsity = float(sparsity)
        self.encoder = GaussianHead(
            observed_dim + treatment_dim, latent_dim, hidden_dims=hidden_dims
        )
        self.decoder = MLP(latent_dim, observed_dim, hidden_dims=hidden_dims)
        self.register_parameter(
            "transition", nn.Parameter(transition_scale * torch.eye(latent_dim))
        )
        self.register_parameter(
            "treatment_effect",
            nn.Parameter(0.05 * torch.randn(latent_dim, treatment_dim)),
        )
        self.register_buffer(
            "process_logvar", torch.log(torch.tensor(0.05**2)).expand(1).clone()
        )
        self.register_buffer(
            "obs_logvar", torch.log(torch.tensor(obs_noise**2)).expand(1).clone()
        )

    def _encode(self, batch: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        action = actions(batch, self.treatment_dim)
        mean, logvar = self.encoder(torch.cat([batch.x, action], dim=-1))
        eps = torch.randn_like(mean)
        return mean + eps * torch.exp(0.5 * logvar), mean, logvar, action

    def _mechanism_mean(self, z: Tensor, action: Tensor) -> Tensor:
        mean = z[:, :-1] @ self.transition.T
        mean = mean + action[:, 1:] @ self.treatment_effect.T
        return mean

    def abduction(self, batch: Batch) -> dict[str, Tensor]:
        z, _, _, action = self._encode(batch)
        mean = self._mechanism_mean(z, action)
        noise = z[:, 1:] - mean
        return {
            "z0": z[:, 0],
            "noise": noise,
            "action": action,
            "horizon": torch.tensor(batch.x.shape[1], device=batch.x.device),
        }

    def action(
        self, noise: dict[str, Tensor], intervention: dict[str, Tensor]
    ) -> dict[str, Tensor]:
        horizon = int(noise["horizon"].item())
        return {**noise, "action": expand_action(intervention["A"], horizon)}

    def prediction(self, context: dict[str, Tensor], horizon: int) -> Tensor:
        z = [context["z0"]]
        action = context["action"]
        noise = context["noise"]
        for step in range(1, horizon):
            next_z = (
                z[-1] @ self.transition.T
                + action[:, step] @ self.treatment_effect.T
                + noise[:, step - 1]
            )
            z.append(next_z)
        latent = torch.stack(z, dim=1)
        return self.decoder(latent)

    def intervene(self, batch: Batch, intervention: dict[str, Tensor]) -> Tensor:
        context = self.action(self.abduction(batch), intervention)
        return self.prediction(context, batch.x.shape[1])

    def counterfactual(
        self, batch: Batch, counterfactual_action: dict[str, Tensor]
    ) -> CounterfactualOutput:
        return CounterfactualOutput(
            factual=batch.x,
            counterfactual=self.intervene(batch, counterfactual_action),
            noise=self.abduction(batch),
            intervention=counterfactual_action,
        )

    def forward(self, batch: Batch) -> dict[str, Tensor]:
        z, mean, logvar, action = self._encode(batch)
        recon = self.decoder(z)
        mechanism = self._mechanism_mean(z, action)
        return {
            "z": z,
            "mean": mean,
            "logvar": logvar,
            "recon": recon,
            "action": action,
            "mechanism": mechanism,
        }

    def loss(self, outputs: dict[str, Tensor], batch: Batch) -> dict[str, Tensor]:
        target = batch.target if batch.target is not None else batch.x
        recon = F.mse_loss(outputs["recon"], target)
        prior_mean = torch.zeros_like(outputs["z"])
        prior_mean[:, 1:] = outputs["mechanism"]
        prior_logvar = self.process_logvar.expand_as(prior_mean)
        kl = gaussian_kl(
            outputs["mean"].reshape(-1, self.state_dim),
            outputs["logvar"].reshape(-1, self.state_dim),
            prior_mean.reshape(-1, self.state_dim),
            prior_logvar.reshape(-1, self.state_dim),
        ).mean()
        sparse = self.sparsity * self.transition.abs().mean()
        total = recon + kl + sparse
        return {"loss": total, "recon": recon, "kl": kl, "sparsity": sparse}

    def get_latent_adjacency(self) -> Tensor | None:
        return self.transition.detach().abs().unsqueeze(-1)

    def identifiability_statement(self) -> str:
        return (
            "TNCM-VAE: an AR(1)/OU latent mechanism with shared exogenous noise; "
            "under the known mechanism the counterfactual trajectory is "
            "identified exactly."
        )
